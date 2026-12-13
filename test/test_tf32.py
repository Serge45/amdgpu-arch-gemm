import struct
import tempfile
import numpy as np
from generator.isa import GpuContext, VgprRange, AccVgprRange
from generator.atoms import MFMA_F32_16x16x8_XF32, MFMA_F32_32x32x4_XF32
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.config import DataType
from generator.scheduler import SchedulingPolicy
from vm.gcn_virtual_machine import GcnVirtualMachine


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _round_tf32(val: float) -> float:
    u = _f32_to_u32(val)
    if (u & 0x7F800000) == 0x7F800000:
        return float(val)
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFE000))[0]


def test_vm_mfma_16x16x8_xf32():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(501)
    a_raw = rng.uniform(-2.0, 2.0, size=(16, 8)).astype(np.float32)
    b_raw = rng.uniform(-2.0, 2.0, size=(8, 16)).astype(np.float32)
    expected = (
        np.vectorize(_round_tf32)(a_raw).astype(np.float32)
        @ np.vectorize(_round_tf32)(b_raw).astype(np.float32)
    )

    for lane in range(64):
        rc = lane % 16
        k_base = (lane // 16) * 2
        for r_idx in range(2):
            vm.v[r_idx][lane] = _f32_to_u32(a_raw[rc, k_base + r_idx])
            vm.v[2 + r_idx][lane] = _f32_to_u32(b_raw[k_base + r_idx, rc])
        for acc_idx in range(4):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_f32_16x16x8_xf32(AccVgprRange(0, 4), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 4))
    vm.run(ctx)
    actual = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4).T
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_vm_mfma_32x32x4_xf32():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(502)
    a_raw = rng.uniform(-2.0, 2.0, size=(32, 4)).astype(np.float32)
    b_raw = rng.uniform(-2.0, 2.0, size=(4, 32)).astype(np.float32)
    expected = (
        np.vectorize(_round_tf32)(a_raw).astype(np.float32)
        @ np.vectorize(_round_tf32)(b_raw).astype(np.float32)
    )

    for lane in range(64):
        rc = lane % 32
        k_base = (lane // 32) * 2
        for r_idx in range(2):
            vm.v[r_idx][lane] = _f32_to_u32(a_raw[rc, k_base + r_idx])
            vm.v[2 + r_idx][lane] = _f32_to_u32(b_raw[k_base + r_idx, rc])
        for acc_idx in range(16):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_f32_32x32x4_xf32(AccVgprRange(0, 16), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 16))
    vm.run(ctx)
    actual = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 4).T
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_tf32_256x224x32_codegen_and_compile():
    block_tile = (256, 224, 32)
    k = GemmKernel(target=GFX942)
    k.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[2]), dtype=DataType.TF32, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[2], block_tile[1]), dtype=DataType.TF32, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(trans_a=True, trans_b=False).set_tiling(
        block_tile=block_tile, wave_group=(4, 1), wave_tiling=(4, 14)
    ).bind_atoms(mma=MFMA_F32_16x16x8_XF32()).set_workgroup_mapping(
        wgm=2, wgm_xcc=8
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        lds_pad_b=8,
        lds_block_size_per_pad_b=256,
        vwb=2,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    cfg, _ = k.to_gemm_solution_config()
    assert cfg.canonical_name.startswith("tf32gemm_tn_"), f"Unexpected canonical_name: {cfg.canonical_name}"
    assert cfg.lds_usage_bytes <= 65536
    asm = k.generate_assembly()
    assert "v_mfma_f32_16x16x8_xf32" in asm
    assert ".vgpr_count: 256" in asm

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = k.compile(tmpdir)
        assert ret == 0, "clang++ failed to compile TF32 kernel"
