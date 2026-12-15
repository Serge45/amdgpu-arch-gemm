import struct
import tempfile
import numpy as np

from generator.isa import GpuContext, FunctionArgument, Sgpr, Vgpr
from generator.config import DataType, GemmSolutionConfig, GemmOptimizations
from generator.scheduler import SchedulingPolicy
from generator.generator import gemm
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.atoms import MFMA_F32_16x16x16_F16
from vm.gcn_virtual_machine import GcnVirtualMachine


def _std_kern_args_with_sk():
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
        FunctionArgument("global_buffer", "skWorkspace", None, 8),
        FunctionArgument("global_buffer", "skFlags", None, 8),
        FunctionArgument("by_value", "skTiles", None, 4),
        FunctionArgument("by_value", "skWgs", None, 4),
    ]


def test_vm_readfirstlane_and_sleep():
    ctx = GpuContext()
    ctx.v_mov_b32(Vgpr(2), 0x12345678)
    ctx.v_readfirstlane_b32(Sgpr(5), Vgpr(2))
    ctx.s_sleep(1)

    vm = GcnVirtualMachine(16, 16, 64)
    vm.run(ctx)
    assert vm.s[5] == 0x12345678


def _run_streamk_vm(
    m: int,
    n: int,
    k: int,
    sk_tiles: int,
    sk_wgs: int,
    cfg: GemmSolutionConfig,
    opt: GemmOptimizations,
    np_dtype,
    cd_kind: str = "fp32",
    alpha: float = 1.25,
    beta: float = 0.5,
    atol: float = 2e-2,
    rtol: float = 2e-2,
    seed: int = 99,
):
    np.random.seed(seed)
    A = np.random.uniform(-1.0, 1.0, size=(m, k)).astype(np_dtype)
    B = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np_dtype)
    if cd_kind == "fp16":
        C = np.random.uniform(-1.0, 1.0, size=(m, n)).astype(np.float16)
        c_bytes = C.tobytes(order="F")
        cd_bpe = 2
    else:
        C = np.random.uniform(-1.0, 1.0, size=(m, n)).astype(np.float32)
        c_bytes = C.tobytes(order="F")
        cd_bpe = 4

    a_order = "C" if cfg.trans_a else "F"
    b_order = "C" if cfg.trans_b else "F"
    lda = k if cfg.trans_a else m
    ldb = n if cfg.trans_b else k

    a_bytes = A.tobytes(order=a_order)
    b_bytes = B.tobytes(order=b_order)
    d_size = m * n * cd_bpe
    mt0, mt1 = cfg.tile_size
    ws_bytes = sk_wgs * mt0 * mt1 * 4
    flags_bytes = sk_wgs * 4
    sentinel_len = 256
    sentinel_byte = 0xA5

    a_off = 0
    b_off = a_off + len(a_bytes)
    c_off = b_off + len(b_bytes)
    d_off = c_off + len(c_bytes)
    ws_off = d_off + d_size + sentinel_len
    flags_off = ws_off + ws_bytes

    vm = GcnVirtualMachine(104, 256, 64)
    vm.vmem.mem[a_off : a_off + len(a_bytes)] = bytearray(a_bytes)
    vm.vmem.mem[b_off : b_off + len(b_bytes)] = bytearray(b_bytes)
    vm.vmem.mem[c_off : c_off + len(c_bytes)] = bytearray(c_bytes)
    vm.vmem.mem[d_off : d_off + d_size + sentinel_len] = bytearray(
        [sentinel_byte] * (d_size + sentinel_len)
    )
    vm.vmem.mem[ws_off : ws_off + ws_bytes] = bytearray(ws_bytes)
    vm.vmem.mem[flags_off : flags_off + flags_bytes] = bytearray(flags_bytes)

    vm.smem.mem[:8] = int.to_bytes(a_off, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_off, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_off, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_off, 8, "little")
    for idx, val in enumerate([m, n, k, lda, ldb, m, m]):
        vm.smem.mem[32 + 4 * idx : 36 + 4 * idx] = int.to_bytes(val, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", alpha)
    vm.smem.mem[64:68] = struct.pack("f", beta)

    num_wg_x = (m + mt0 - 1) // mt0
    num_wg_y = (n + mt1 - 1) // mt1
    vm.smem.mem[68:72] = int.to_bytes(num_wg_x, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(num_wg_y, 4, "little")
    vm.smem.mem[76:80] = int.to_bytes(1, 4, "little")
    vm.smem.mem[80:88] = int.to_bytes(ws_off, 8, "little")
    vm.smem.mem[88:96] = int.to_bytes(flags_off, 8, "little")
    vm.smem.mem[96:100] = int.to_bytes(sk_tiles, 4, "little")
    vm.smem.mem[100:104] = int.to_bytes(sk_wgs, 4, "little")

    ctx = GpuContext()
    gemm(ctx, f"sk_{m}x{n}x{k}_t{sk_tiles}_w{sk_wgs}", "gfx942", cfg, opt, _std_kern_args_with_sk())

    num_threads = cfg.num_workitems
    # Reverse pid order guarantees all producers publish flags/partials before consumers spin.
    for pid in reversed(range(sk_wgs)):
        vm.s = [0] * 104
        vm.s[2] = pid
        vm.s[3] = 0
        vm.s[4] = 0
        vm.v[0] = list(range(num_threads))
        vm.run(ctx)

    out_np_dtype = np.float16 if cd_kind == "fp16" else np.float32
    gpu_d = np.frombuffer(bytes(vm.vmem.mem[d_off : d_off + d_size]), dtype=out_np_dtype).reshape(
        (n, m)
    ).T.astype(np.float32)
    ref_d = alpha * (A.astype(np.float32) @ B.astype(np.float32)) + beta * C.astype(np.float32)
    if cd_kind == "fp16":
        ref_d = ref_d.astype(np.float16).astype(np.float32)

    assert np.allclose(gpu_d, ref_d, atol=atol, rtol=rtol)
    # All Stream-K flags must self-reset back to 0
    assert bytes(vm.vmem.mem[flags_off : flags_off + flags_bytes]) == bytes(flags_bytes)
    sentinel_after = bytes(vm.vmem.mem[d_off + d_size : d_off + d_size + sentinel_len])
    assert sentinel_after == bytes([sentinel_byte] * sentinel_len)


def test_streamk_sgemm_nn_partial_and_edge():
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
    # 2x2=4 tiles, P=3 WGs, sk_tiles=4
    _run_streamk_vm(35, 37, 67, sk_tiles=4, sk_wgs=3, cfg=cfg, opt=opt, np_dtype=np.float32, beta=0.5)


def test_streamk_hgemm_tn_multiproducer_fp16():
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
    # 2x2=4 tiles, P=6 WGs (multiple producers per tile!), K=261 (tail_k + small_k slices)
    _run_streamk_vm(35, 37, 261, sk_tiles=4, sk_wgs=6, cfg=cfg, opt=opt, np_dtype=np.float16, cd_kind="fp16", beta=0.5)


def test_streamk_hgemm_tn_hybrid_sk_and_dp():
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
    # 3x2=6 tiles, P=2 WGs, sk_tiles=2, dp_tiles=4 (each WG runs SK + 2 DP tiles)
    _run_streamk_vm(70, 64, 192, sk_tiles=2, sk_wgs=2, cfg=cfg, opt=opt, np_dtype=np.float16, cd_kind="fp16", beta=0.25)


def test_streamk_hgemm_tn_hybrid_wgm2():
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
        wgm=2,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE, wgm=2)
    opt.plr = 1
    opt.gw = 1
    # 3x2=6 tiles (odd num_wg_x=3 exercises both full WGM strip and remainder strip!)
    _run_streamk_vm(70, 64, 192, sk_tiles=4, sk_wgs=3, cfg=cfg, opt=opt, np_dtype=np.float16, cd_kind="fp16", beta=0.5)


def test_streamk_clang_compile_256x224():
    k = GemmKernel(name="streamk_hgemm_compile", target=GFX942)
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
    assert "sc0 sc1" in asm
    assert "v_readfirstlane_b32" in asm
    assert "s_sleep 1" in asm
    with tempfile.TemporaryDirectory() as tmpdir:
        assert k.compile(tmpdir) == 0
