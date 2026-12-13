import struct
import tempfile
import numpy as np
from generator.isa import GpuContext, VgprRange, AccVgprRange
from generator.atoms import MFMA_F32_16x16x16_BF16, MFMA_F32_32x32x8_BF16
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.config import DataType
from generator.scheduler import SchedulingPolicy
from vm.gcn_virtual_machine import GcnVirtualMachine


def _f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (u32 >> 16) & 0xFFFF


def _bf16_u16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def test_vm_mfma_16x16x16_bf16():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(123)
    a_raw = rng.uniform(-1.0, 1.0, size=(16, 16)).astype(np.float32)
    b_raw = rng.uniform(-1.0, 1.0, size=(16, 16)).astype(np.float32)

    a_bf16 = np.vectorize(_f32_to_bf16_u16)(a_raw)
    b_bf16 = np.vectorize(_f32_to_bf16_u16)(b_raw)
    a_ref = np.vectorize(_bf16_u16_to_f32)(a_bf16).astype(np.float32)
    b_ref = np.vectorize(_bf16_u16_to_f32)(b_bf16).astype(np.float32)
    expected = a_ref @ b_ref

    for lane in range(64):
        row = lane % 16
        k_base = (lane // 16) * 4
        for r_idx in range(2):
            lo_a = int(a_bf16[row, k_base + r_idx * 2])
            hi_a = int(a_bf16[row, k_base + r_idx * 2 + 1])
            vm.v[r_idx][lane] = lo_a | (hi_a << 16)
            lo_b = int(b_bf16[k_base + r_idx * 2, row])
            hi_b = int(b_bf16[k_base + r_idx * 2 + 1, row])
            vm.v[2 + r_idx][lane] = lo_b | (hi_b << 16)
        for acc_idx in range(4):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_f32_16x16x16bf16_1k(AccVgprRange(0, 4), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 4))
    vm.run(ctx)
    actual = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4).T
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_vm_mfma_32x32x8_bf16():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(456)
    a_raw = rng.uniform(-1.0, 1.0, size=(32, 8)).astype(np.float32)
    b_raw = rng.uniform(-1.0, 1.0, size=(8, 32)).astype(np.float32)

    a_bf16 = np.vectorize(_f32_to_bf16_u16)(a_raw)
    b_bf16 = np.vectorize(_f32_to_bf16_u16)(b_raw)
    a_ref = np.vectorize(_bf16_u16_to_f32)(a_bf16).astype(np.float32)
    b_ref = np.vectorize(_bf16_u16_to_f32)(b_bf16).astype(np.float32)
    expected = a_ref @ b_ref

    for lane in range(64):
        row = lane % 32
        k_base = (lane // 32) * 4
        for r_idx in range(2):
            lo_a = int(a_bf16[row, k_base + r_idx * 2])
            hi_a = int(a_bf16[row, k_base + r_idx * 2 + 1])
            vm.v[r_idx][lane] = lo_a | (hi_a << 16)
            lo_b = int(b_bf16[k_base + r_idx * 2, row])
            hi_b = int(b_bf16[k_base + r_idx * 2 + 1, row])
            vm.v[2 + r_idx][lane] = lo_b | (hi_b << 16)
        for acc_idx in range(16):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_f32_32x32x8bf16_1k(AccVgprRange(0, 16), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 16))
    vm.run(ctx)
    actual = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 2).T
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_bgemm_256x224x64_codegen_and_compile():
    block_tile = (256, 224, 64)
    k = GemmKernel(target=GFX942)
    k.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[2]), dtype=DataType.BF16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[2], block_tile[1]), dtype=DataType.BF16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(trans_a=True, trans_b=False).set_tiling(
        block_tile=block_tile, wave_group=(4, 1), wave_tiling=(4, 14)
    ).bind_atoms(mma=MFMA_F32_16x16x16_BF16()).set_schedule(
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

    cfg, _ = k.to_gemm_solution_config()
    assert cfg.canonical_name.startswith("bgemm_tn_"), f"Unexpected canonical_name: {cfg.canonical_name}"
    asm = k.generate_assembly()
    assert "v_mfma_f32_16x16x16bf16_1k" in asm
    assert "v_mfma_f32_16x16x16f16" not in asm

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = k.compile(tmpdir)
        assert ret == 0, "clang++ failed to compile BF16 kernel"
