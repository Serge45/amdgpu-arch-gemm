import struct
import tempfile
import numpy as np

from generator.isa import GpuContext, FunctionArgument, Sgpr
from generator.config import DataType, GemmSolutionConfig, GemmOptimizations
from generator.scheduler import SchedulingPolicy
from generator.generator import gemm
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.atoms import MFMA_F32_16x16x16_F16
from vm.gcn_virtual_machine import GcnVirtualMachine


def _std_kern_args_with_splitk():
    return [
        FunctionArgument("global_buffer", "a", None, 8),
        FunctionArgument("global_buffer", "b", None, 8),
        FunctionArgument("global_buffer", "c", None, 8),
        FunctionArgument("global_buffer", "d", None, 8),
        FunctionArgument("by_value", "m", None, 4),
        FunctionArgument("by_value", "n", None, 4),
        FunctionArgument("by_value", "k", None, 4),
        FunctionArgument("by_value", "lda", None, 4),
        FunctionArgument("by_value", "ldb", None, 4),
        FunctionArgument("by_value", "ldc", None, 4),
        FunctionArgument("by_value", "ldd", None, 4),
        FunctionArgument("by_value", "alpha", None, 4),
        FunctionArgument("by_value", "beta", None, 4),
        FunctionArgument("by_value", "numWorkgroupX", None, 4),
        FunctionArgument("by_value", "numWorkgroupY", None, 4),
        FunctionArgument("by_value", "splitK", None, 4),
    ]


def test_vm_s_add_u32_and_s_addc_u32_carry():
    ctx = GpuContext()
    ctx.s_mov_b32(Sgpr(0), 0xFFFFFF00)
    ctx.s_mov_b32(Sgpr(1), 0x00000200)
    ctx.s_mov_b32(Sgpr(2), 0x00000001)
    ctx.s_mov_b32(Sgpr(3), 0x00000005)
    ctx.s_add_u32(Sgpr(4), Sgpr(0), Sgpr(1))
    ctx.s_addc_u32(Sgpr(5), Sgpr(2), Sgpr(3))

    vm = GcnVirtualMachine(16, 16, 64)
    vm.run(ctx)
    assert vm.s[4] == 0x00000100
    assert vm.s[5] == 7
    assert vm.scc == 0


def _run_splitk_vm(
    m: int,
    n: int,
    k: int,
    split_k: int,
    cfg: GemmSolutionConfig,
    opt: GemmOptimizations,
    np_dtype,
    alpha: float = 1.5,
    beta: float = 0.0,
    atol: float = 2e-2,
    rtol: float = 2e-2,
    seed: int = 77,
):
    np.random.seed(seed)
    A = np.random.uniform(-1.0, 1.0, size=(m, k)).astype(np_dtype)
    B = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np_dtype)
    C = np.random.uniform(-1.0, 1.0, size=(m, n)).astype(np.float32)

    a_order = "C" if cfg.trans_a else "F"
    b_order = "C" if cfg.trans_b else "F"
    lda = k if cfg.trans_a else m
    ldb = n if cfg.trans_b else k

    a_bytes = A.tobytes(order=a_order)
    b_bytes = B.tobytes(order=b_order)
    c_bytes = C.tobytes(order="F")

    ws_slice_bytes = m * n * 4
    ws_total_bytes = split_k * ws_slice_bytes
    sentinel_len = 256
    sentinel_byte = 0xA5

    a_off = 0
    b_off = a_off + len(a_bytes)
    c_off = b_off + len(b_bytes)
    d_off = c_off + len(c_bytes)

    vm = GcnVirtualMachine(104, 256, 64)
    vm.vmem.mem[a_off : a_off + len(a_bytes)] = bytearray(a_bytes)
    vm.vmem.mem[b_off : b_off + len(b_bytes)] = bytearray(b_bytes)
    vm.vmem.mem[c_off : c_off + len(c_bytes)] = bytearray(c_bytes)
    vm.vmem.mem[d_off : d_off + ws_total_bytes + sentinel_len] = bytearray(
        [sentinel_byte] * (ws_total_bytes + sentinel_len)
    )

    vm.smem.mem[:8] = int.to_bytes(a_off, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_off, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_off, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_off, 8, "little")
    for idx, val in enumerate([m, n, k, lda, ldb, m, m]):
        vm.smem.mem[32 + 4 * idx : 36 + 4 * idx] = int.to_bytes(val, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", alpha)
    vm.smem.mem[64:68] = struct.pack("f", beta)

    mt0, mt1 = cfg.tile_size
    num_wg_x = (m + mt0 - 1) // mt0
    num_wg_y = (n + mt1 - 1) // mt1
    vm.smem.mem[68:72] = int.to_bytes(num_wg_x, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(num_wg_y, 4, "little")
    vm.smem.mem[76:80] = int.to_bytes(split_k, 4, "little")

    ctx = GpuContext()
    gemm(ctx, f"splitk_{m}x{n}x{k}_s{split_k}", "gfx942", cfg, opt, _std_kern_args_with_splitk())

    num_threads = cfg.num_workitems
    for wg_z in range(split_k):
        for wg_y in range(num_wg_y):
            for wg_x in range(num_wg_x):
                vm.s = [0] * 104
                vm.s[2] = wg_x
                vm.s[3] = wg_y
                vm.s[4] = wg_z
                vm.v[0] = list(range(num_threads))
                vm.run(ctx)

    ws = np.frombuffer(
        bytes(vm.vmem.mem[d_off : d_off + ws_total_bytes]),
        dtype=np.float32,
    ).reshape((split_k, n, m)).transpose(0, 2, 1)
    gpu_d = alpha * ws.sum(axis=0) + beta * C
    ref_d = alpha * (A.astype(np.float32) @ B.astype(np.float32)) + beta * C

    assert np.allclose(gpu_d, ref_d, atol=atol, rtol=rtol)
    sentinel_after = bytes(vm.vmem.mem[d_off + ws_total_bytes : d_off + ws_total_bytes + sentinel_len])
    assert sentinel_after == bytes([sentinel_byte] * sentinel_len)


def test_splitk_sgemm_nn_beta_nonzero():
    cfg = GemmSolutionConfig(
        a_type=DataType.FP32,
        b_type=DataType.FP32,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 4),
        wave_group=(1, 1),
        wave_tiling=(2, 2),
        depth_k=8,
        trans_a=False,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=False,
        vector_ds_read=True,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_splitk_vm(35, 37, 67, 3, cfg, opt, np.float32, alpha=1.25, beta=0.5)


def test_splitk_hgemm_tn_dtva_pgr2():
    cfg = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP16,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16),
        wave_group=(1, 1),
        wave_tiling=(2, 2),
        depth_k=64,
        trans_a=True,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        dtva_pgr2=True,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    # K=261 = 4*64 + 5: split_k=3 gives slices of 2*64, 2*64, 5 (small_k + tail_k)
    _run_splitk_vm(35, 37, 261, 3, cfg, opt, np.float16, alpha=1.0, beta=0.5)
    # split_k=4 gives slices of 2*64, 1*64 (small_k), 1*64, 5 (small_k + tail_k)
    _run_splitk_vm(35, 37, 261, 4, cfg, opt, np.float16, alpha=1.0, beta=0.0)


def test_splitk_hgemm_tn_small_k_edge():
    cfg = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP16,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16),
        wave_group=(1, 1),
        wave_tiling=(2, 2),
        depth_k=64,
        trans_a=True,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        dtva_pgr2=True,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_splitk_vm(19, 21, 100, 3, cfg, opt, np.float16, alpha=1.0, beta=0.25)


def test_splitk_clang_compile_hgemm():
    k = GemmKernel(name="splitk_hgemm_compile", target=GFX942)
    k.set_inputs(
        A=Tensor((256, 64), DataType.FP16, LayoutType.ROW_MAJOR),
        B=Tensor((64, 224), DataType.FP16, LayoutType.COL_MAJOR),
        C=Tensor((256, 224), DataType.FP16, LayoutType.COL_MAJOR),
    ).set_transposes(True, False).set_tiling((256, 224, 64), (4, 1), (4, 14)).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        lds_pad_b=16,
        lds_block_size_per_pad_b=256,
        vwb=2,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )
    asm = k.generate_assembly()
    assert ".amdhsa_system_sgpr_workgroup_id_z 1" in asm
    with tempfile.TemporaryDirectory() as tmpdir:
        assert k.compile(tmpdir) == 0
