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


def _run_vm_gemm(
    m: int,
    n: int,
    k: int,
    cfg: GemmSolutionConfig,
    opt: GemmOptimizations,
    np_dtype,
    cd_np_dtype,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    seed: int = 42,
):
    vm = GcnVirtualMachine(104, 256, 64)
    ctx = GpuContext()
    for i in range(64):
        vm.v[0][i] = i
    vm.s[0] = vm.s[1] = vm.s[2] = vm.s[3] = 0

    np.random.seed(seed)
    if np_dtype == np.int8:
        A = np.random.randint(-3, 4, size=(m, k), dtype=np.int8)
        B = np.random.randint(-3, 4, size=(k, n), dtype=np.int8)
    else:
        A = np.random.uniform(-1.0, 1.0, size=(m, k)).astype(np_dtype)
        B = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np_dtype)

    a_order = "C" if cfg.trans_a else "F"
    b_order = "C" if cfg.trans_b else "F"
    lda = k if cfg.trans_a else m
    ldb = n if cfg.trans_b else k

    a_bytes = A.tobytes(order=a_order)
    b_bytes = B.tobytes(order=b_order)
    cd_bpe = np.dtype(cd_np_dtype).itemsize
    c_size = m * n * cd_bpe
    d_size = m * n * cd_bpe

    a_off = 0
    b_off = a_off + len(a_bytes)
    c_off = b_off + len(b_bytes)
    d_off = c_off + c_size

    vm.vmem.mem[a_off : a_off + len(a_bytes)] = bytearray(a_bytes)
    vm.vmem.mem[b_off : b_off + len(b_bytes)] = bytearray(b_bytes)
    vm.vmem.mem[c_off : c_off + c_size] = bytearray(c_size)

    vm.smem.mem[:8] = int.to_bytes(a_off, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_off, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_off, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_off, 8, "little")
    for idx, val in enumerate([m, n, k, lda, ldb, m, m]):
        vm.smem.mem[32 + 4 * idx : 36 + 4 * idx] = int.to_bytes(val, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 0.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

    gemm(ctx, f"tail_k_{m}x{n}x{k}", "gfx942", cfg, opt, _std_kern_args())
    vm.run(ctx)

    acc_dtype = np.int32 if np_dtype == np.int8 else np.float32
    ref = A.astype(acc_dtype) @ B.astype(acc_dtype)
    d_out = np.frombuffer(vm.vmem.mem[d_off : d_off + d_size], dtype=cd_np_dtype).reshape((n, m)).T
    assert np.allclose(d_out, ref, atol=atol, rtol=rtol), (
        f"Tail-K failed for ({m},{n},{k}): max diff={np.max(np.abs(d_out - ref))}"
    )


@pytest.mark.parametrize("k", [1, 7, 19, 35])
def test_tail_k_sgemm_nn(k):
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
    _run_vm_gemm(32, 32, k, cfg, opt, np.float32, np.float32)


@pytest.mark.parametrize("k", [1, 17, 65, 100])
def test_tail_k_hgemm_tn_standard_lds(k):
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
    _run_vm_gemm(32, 32, k, cfg, opt, np.float16, np.float32)


@pytest.mark.parametrize("k", [7, 65, 131])
def test_tail_k_hgemm_tn_dtva_pgr2(k):
    cfg = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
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
    _run_vm_gemm(32, 32, k, cfg, opt, np.float16, np.float32)


@pytest.mark.parametrize("k", [1, 7, 65, 131])
def test_tail_k_hgemm_nn_dtva_perm(k):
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
    _run_vm_gemm(32, 32, k, cfg, opt, np.float16, np.float32)


@pytest.mark.parametrize("k", [5, 37, 133])
def test_tail_k_int8_tn(k):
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
    _run_vm_gemm(16, 16, k, cfg, opt, np.int8, np.int32, atol=0, rtol=0)


def test_tail_k_clang_compile_hgemm_and_fp8():
    k_hgemm = GemmKernel(name="tail_k_hgemm_compile", target=GFX942)
    k_hgemm.set_inputs(
        A=Tensor((256, 100), DataType.FP16, LayoutType.ROW_MAJOR),
        B=Tensor((100, 224), DataType.FP16, LayoutType.COL_MAJOR),
        C=Tensor((256, 224), DataType.FP16, LayoutType.COL_MAJOR),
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

    k_fp8 = GemmKernel(name="tail_k_fp8_compile", target=GFX942)
    k_fp8.set_inputs(
        A=Tensor((256, 131), DataType.FP8, LayoutType.ROW_MAJOR),
        B=Tensor((131, 224), DataType.FP8, LayoutType.COL_MAJOR),
        C=Tensor((256, 224), DataType.BF16, LayoutType.COL_MAJOR),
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
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        assert k_hgemm.compile(tmpdir) == 0
        assert k_fp8.compile(tmpdir) == 0


def test_tail_k_hgemm_tn_vec_and_partial():
    # K=101 with depth_k=64 -> K_rem=37 = 2*16 + 5 (exercises both full-k_mfma dwordx2 and partial batched loads)
    cfg = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16),
        wave_group=(1, 1),
        wave_tiling=(2, 2),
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
    _run_vm_gemm(32, 32, 101, cfg, opt, np.float16, np.float32)


def test_tail_k_assembly_batched_and_vec():
    k = GemmKernel(name="tail_k_asm_check", target=GFX942)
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
    start = asm.index(".L_tail_k_asm_check_tail_k_loop:")
    end = asm.index(".L_tail_k_asm_check_tail_k_done:")
    tail_section = asm[start:end]
    assert "buffer_load_dwordx2" in tail_section
    assert tail_section.count("s_waitcnt vmcnt(0)") <= 4
