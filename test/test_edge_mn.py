import struct
import tempfile
import numpy as np
import pytest

from generator.isa import GpuContext, FunctionArgument
from generator.config import DataType, GemmSolutionConfig, GemmOptimizations
from generator.scheduler import SchedulingPolicy
from generator.generator import gemm
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.atoms import (
    MFMA_F32_16x16x16_F16,
    MFMA_F32_16x16x32_FP8,
)
from vm.gcn_virtual_machine import GcnVirtualMachine


def _std_kern_args():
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
    ]


def _fp32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def _bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _run_edge_vm(
    m: int,
    n: int,
    k: int,
    cfg: GemmSolutionConfig,
    opt: GemmOptimizations,
    np_dtype,
    cd_kind: str,  # "fp32", "fp16", "bf16", "int32"
    alpha: float = 1.0,
    beta: float = 0.0,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    seed: int = 123,
    inplace: bool = False,
):
    np.random.seed(seed)
    if np_dtype == np.int8:
        A = np.random.randint(-3, 4, size=(m, k), dtype=np.int8)
        B = np.random.randint(-3, 4, size=(k, n), dtype=np.int8)
    else:
        A = np.random.uniform(-1.0, 1.0, size=(m, k)).astype(np_dtype)
        B = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np_dtype)

    if cd_kind == "int32":
        C = np.random.randint(-5, 6, size=(m, n), dtype=np.int32)
        c_bytes = C.tobytes(order="F")
        cd_bpe = 4
    elif cd_kind == "fp32":
        C = np.random.uniform(-1.0, 1.0, size=(m, n)).astype(np.float32)
        c_bytes = C.tobytes(order="F")
        cd_bpe = 4
    elif cd_kind == "fp16":
        C = np.random.uniform(-1.0, 1.0, size=(m, n)).astype(np.float16)
        c_bytes = C.tobytes(order="F")
        cd_bpe = 2
    elif cd_kind == "bf16":
        C_f32 = np.random.uniform(-1.0, 1.0, size=(m, n)).astype(np.float32)
        C_u16 = _fp32_to_bf16_u16(C_f32)
        C = _bf16_u16_to_fp32(C_u16)
        c_bytes = C_u16.tobytes(order="F")
        cd_bpe = 2
    else:
        raise ValueError(cd_kind)

    a_order = "C" if cfg.trans_a else "F"
    b_order = "C" if cfg.trans_b else "F"
    lda = k if cfg.trans_a else m
    ldb = n if cfg.trans_b else k

    a_bytes = A.tobytes(order=a_order)
    b_bytes = B.tobytes(order=b_order)
    d_size = m * n * cd_bpe

    a_off = 0
    b_off = a_off + len(a_bytes)
    c_off = b_off + len(b_bytes)
    d_off = c_off if inplace else c_off + len(c_bytes)
    sentinel_len = 256
    sentinel_byte = 0xA5

    vm = GcnVirtualMachine(104, 256, 64)
    vm.vmem.mem[a_off : a_off + len(a_bytes)] = bytearray(a_bytes)
    vm.vmem.mem[b_off : b_off + len(b_bytes)] = bytearray(b_bytes)
    if inplace:
        vm.vmem.mem[c_off : c_off + len(c_bytes)] = bytearray(c_bytes)
        vm.vmem.mem[d_off + d_size : d_off + d_size + sentinel_len] = bytearray([sentinel_byte] * sentinel_len)
    else:
        vm.vmem.mem[c_off : c_off + len(c_bytes)] = bytearray(c_bytes)
        # Fill D + sentinel region with 0xA5 to verify OOB stores never corrupt memory
        vm.vmem.mem[d_off : d_off + d_size + sentinel_len] = bytearray([sentinel_byte] * (d_size + sentinel_len))

    vm.smem.mem[:8] = int.to_bytes(a_off, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_off, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_off, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_off, 8, "little")
    for idx, val in enumerate([m, n, k, lda, ldb, m, m]):
        vm.smem.mem[32 + 4 * idx : 36 + 4 * idx] = int.to_bytes(val, 4, "little")
    if cd_kind == "int32":
        vm.smem.mem[60:64] = int.to_bytes(int(alpha), 4, "little", signed=True)
        vm.smem.mem[64:68] = int.to_bytes(int(beta), 4, "little", signed=True)
    else:
        vm.smem.mem[60:64] = struct.pack("f", alpha)
        vm.smem.mem[64:68] = struct.pack("f", beta)

    mt0, mt1 = cfg.tile_size
    num_wg_x = (m + mt0 - 1) // mt0
    num_wg_y = (n + mt1 - 1) // mt1
    vm.smem.mem[68:72] = int.to_bytes(num_wg_x, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(num_wg_y, 4, "little")

    ctx = GpuContext()
    gemm(ctx, f"edge_{m}x{n}x{k}", "gfx942", cfg, opt, _std_kern_args())

    for wg_x in range(num_wg_x):
        for wg_y in range(num_wg_y):
            vm.s[0] = vm.s[1] = 0
            vm.s[2] = wg_x
            vm.s[3] = wg_y
            for t in range(64):
                vm.v[0][t] = t
            for a_idx in range(len(vm.a)):
                for t in range(64):
                    vm.a[a_idx][t] = 0
            vm.pc = 0
            vm.run(ctx)

    # Check sentinel memory untouched
    assert vm.vmem.mem[d_off + d_size : d_off + d_size + sentinel_len] == bytearray(
        [sentinel_byte] * sentinel_len
    ), "OOB store overwrote sentinel memory past D!"

    if cd_kind == "int32":
        ref = (A.astype(np.int32) @ B.astype(np.int32)) + int(beta) * C
        d_out = np.frombuffer(vm.vmem.mem[d_off : d_off + d_size], dtype=np.int32).reshape((n, m)).T
    else:
        ref = alpha * (A.astype(np.float32) @ B.astype(np.float32)) + beta * C.astype(np.float32)
        if cfg.activation == "relu":
            ref = np.maximum(ref, 0.0)
        if cd_kind == "fp32":
            d_out = np.frombuffer(vm.vmem.mem[d_off : d_off + d_size], dtype=np.float32).reshape((n, m)).T
        elif cd_kind == "fp16":
            d_out = np.frombuffer(vm.vmem.mem[d_off : d_off + d_size], dtype=np.float16).reshape((n, m)).T.astype(np.float32)
        elif cd_kind == "bf16":
            d_u16 = np.frombuffer(vm.vmem.mem[d_off : d_off + d_size], dtype=np.uint16).reshape((n, m)).T
            d_out = _bf16_u16_to_fp32(d_u16)

    assert np.allclose(d_out, ref, atol=atol, rtol=rtol), (
        f"Edge M/N failed for ({m},{n},{k}) {cd_kind}: max diff={np.max(np.abs(d_out - ref))}"
    )


@pytest.mark.parametrize("shape", [(1, 1, 1), (17, 23, 19), (31, 13, 9), (35, 37, 19)])
def test_edge_mn_sgemm_nn(shape):
    m, n, k = shape
    cfg = GemmSolutionConfig(
        a_type=DataType.FP32,
        b_type=DataType.FP32,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(32, 32, 1, 2),
        wave_group=(1, 1),
        wave_tiling=(1, 1),
        depth_k=8,
        trans_a=False,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=False,
    )
    opt = GemmOptimizations(0)
    _run_edge_vm(m, n, k, cfg, opt, np.float32, "fp32")


@pytest.mark.parametrize("shape", [(1, 1, 1), (17, 23, 37), (25, 19, 65)])
@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_edge_mn_hgemm_tn_standard_lds(shape, beta):
    m, n, k = shape
    cfg = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16),
        wave_group=(1, 1),
        wave_tiling=(2, 2),
        depth_k=32,
        trans_a=True,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=False,
        vector_ds_read=True,
        ds_read_b128=True,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_edge_vm(m, n, k, cfg, opt, np.float16, "fp32", beta=beta)


def test_edge_mn_hgemm_fp16_out_dtva_pgr2_relu():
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
        activation="relu",
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_edge_vm(19, 21, 67, cfg, opt, np.float16, "fp16", atol=2e-2, rtol=2e-2)


def test_edge_mn_hgemm_bf16_out_dtva_tn():
    cfg = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.BF16,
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
    _run_edge_vm(19, 21, 67, cfg, opt, np.float16, "bf16", beta=0.5, atol=5e-2, rtol=5e-2)


def test_edge_mn_hgemm_fp32_out_dtva_nn():
    cfg = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16),
        wave_group=(1, 1),
        wave_tiling=(2, 2),
        depth_k=64,
        trans_a=False,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=False,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_edge_vm(19, 21, 67, cfg, opt, np.float16, "fp32", beta=0.5)


def test_edge_mn_int8_to_int32():
    cfg = GemmSolutionConfig(
        a_type=DataType.INT8,
        b_type=DataType.INT8,
        cd_type=DataType.INT32,
        scalar_type=DataType.INT32,
        mfma=(16, 16, 1, 32),
        wave_group=(1, 1),
        wave_tiling=(1, 1),
        depth_k=64,
        trans_a=True,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=False,
        vector_ds_read=True,
        ds_read_b128=True,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_edge_vm(13, 11, 37, cfg, opt, np.int8, "int32", atol=0, rtol=0)


def test_edge_mn_clang_compile_hgemm_and_fp8():
    k_hgemm = GemmKernel(name="edge_mn_hgemm_compile", target=GFX942)
    k_hgemm.set_inputs(
        A=Tensor((257, 100), DataType.FP16, LayoutType.ROW_MAJOR),
        B=Tensor((100, 225), DataType.FP16, LayoutType.COL_MAJOR),
        C=Tensor((257, 225), DataType.FP16, LayoutType.COL_MAJOR),
    ).set_transposes(True, False).set_tiling((256, 224, 64), (2, 2), (4, 7)).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=True,
        ds_read_b128=True,
        vector_ds_read=True,
        direct_to_vgpr_a=True,
        dtva_pgr2=True,
        lds_pad_b=16,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    k_fp8 = GemmKernel(name="edge_mn_fp8_compile", target=GFX942)
    k_fp8.set_inputs(
        A=Tensor((257, 131), DataType.FP8, LayoutType.ROW_MAJOR),
        B=Tensor((131, 225), DataType.FP8, LayoutType.COL_MAJOR),
        C=Tensor((257, 225), DataType.BF16, LayoutType.COL_MAJOR),
    ).set_transposes(True, False).set_tiling((256, 224, 128), (2, 2), (4, 7)).bind_atoms(
        mma=MFMA_F32_16x16x32_FP8()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=True,
        ds_read_b128=True,
        vector_ds_read=True,
        direct_to_vgpr_a=True,
        dtva_pgr2=True,
        lds_pad_b=32,
        activation="silu",
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        assert k_hgemm.compile(tmpdir) == 0
        assert k_fp8.compile(tmpdir) == 0


def test_edge_shift_sgemm_nn_beta_nonzero():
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
    _run_edge_vm(35, 37, 19, cfg, opt, np.float32, "fp32", beta=0.5)


def test_edge_shift_hgemm_tn_fp16_out():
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
    _run_edge_vm(35, 37, 64, cfg, opt, np.float16, "fp16", beta=0.5, atol=2e-2, rtol=2e-2)


def test_edge_shift_inplace_race_safety():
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
    _run_edge_vm(35, 37, 19, cfg, opt, np.float32, "fp32", beta=0.5, inplace=True)


def test_edge_mn_wgm2_odd_num_wg_x():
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
        wgm_xcc=1,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE, wgm=2, wgm_xcc=1)
    opt.plr = 1
    opt.gw = 1
    _run_edge_vm(70, 64, 64, cfg, opt, np.float16, "fp16", beta=0.25, atol=2e-2, rtol=2e-2)
