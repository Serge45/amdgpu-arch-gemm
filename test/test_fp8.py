import tempfile
import numpy as np
from generator.isa import GpuContext, VgprRange, AccVgprRange
from generator.atoms import MFMA_F32_16x16x32_FP8, MFMA_F32_32x32x16_FP8
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.config import DataType
from generator.scheduler import SchedulingPolicy
from vm.gcn_virtual_machine import GcnVirtualMachine


def _f32_to_fp8_e4m3_fnuz_u8(val: float) -> int:
    if np.isnan(val):
        return 0x80
    if val == 0.0:
        return 0x00
    sign = 0x80 if val < 0.0 else 0x00
    af = abs(float(val))
    if af >= 240.0:
        return sign | 0x7F
    m_norm, exp_unbiased = np.frexp(af)
    be = (exp_unbiased - 1) + 8
    if be >= 1:
        frac = 2.0 * m_norm - 1.0
        mant = int(round(frac * 8.0))
        if mant >= 8:
            mant = 0
            be += 1
        if be > 15:
            return sign | 0x7F
        return sign | (be << 3) | mant
    mant = int(round(af * 1024.0))
    if mant >= 8:
        return sign | (1 << 3)
    if mant == 0:
        return 0x00
    return sign | mant


def test_vm_mfma_16x16x32_fp8():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(101)
    a_raw = rng.uniform(-2.0, 2.0, size=(16, 32)).astype(np.float32)
    b_raw = rng.uniform(-2.0, 2.0, size=(32, 16)).astype(np.float32)

    a_fp8 = np.vectorize(_f32_to_fp8_e4m3_fnuz_u8)(a_raw)
    b_fp8 = np.vectorize(_f32_to_fp8_e4m3_fnuz_u8)(b_raw)
    a_ref = np.vectorize(vm._unpack_fp8_e4m3_fnuz)(a_fp8).astype(np.float32)
    b_ref = np.vectorize(vm._unpack_fp8_e4m3_fnuz)(b_fp8).astype(np.float32)
    expected = a_ref @ b_ref

    for lane in range(64):
        row = lane % 16
        k_base = (lane // 16) * 8
        for r_idx in range(2):
            word_a = 0
            word_b = 0
            for byte_i in range(4):
                word_a |= (int(a_fp8[row, k_base + r_idx * 4 + byte_i]) & 0xFF) << (byte_i * 8)
                word_b |= (int(b_fp8[k_base + r_idx * 4 + byte_i, row]) & 0xFF) << (byte_i * 8)
            vm.v[r_idx][lane] = word_a
            vm.v[2 + r_idx][lane] = word_b
        for acc_idx in range(4):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_f32_16x16x32_fp8_fp8(AccVgprRange(0, 4), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 4))
    vm.run(ctx)
    actual = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4).T
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_vm_mfma_32x32x16_fp8():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(202)
    a_raw = rng.uniform(-2.0, 2.0, size=(32, 16)).astype(np.float32)
    b_raw = rng.uniform(-2.0, 2.0, size=(16, 32)).astype(np.float32)

    a_fp8 = np.vectorize(_f32_to_fp8_e4m3_fnuz_u8)(a_raw)
    b_fp8 = np.vectorize(_f32_to_fp8_e4m3_fnuz_u8)(b_raw)
    a_ref = np.vectorize(vm._unpack_fp8_e4m3_fnuz)(a_fp8).astype(np.float32)
    b_ref = np.vectorize(vm._unpack_fp8_e4m3_fnuz)(b_fp8).astype(np.float32)
    expected = a_ref @ b_ref

    for lane in range(64):
        row = lane % 32
        k_base = (lane // 32) * 8
        for r_idx in range(2):
            word_a = 0
            word_b = 0
            for byte_i in range(4):
                word_a |= (int(a_fp8[row, k_base + r_idx * 4 + byte_i]) & 0xFF) << (byte_i * 8)
                word_b |= (int(b_fp8[k_base + r_idx * 4 + byte_i, row]) & 0xFF) << (byte_i * 8)
            vm.v[r_idx][lane] = word_a
            vm.v[2 + r_idx][lane] = word_b
        for acc_idx in range(16):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_f32_32x32x16_fp8_fp8(AccVgprRange(0, 16), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 16))
    vm.run(ctx)
    actual = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 16).T
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_fp8_256x224x128_codegen_and_compile():
    block_tile = (256, 224, 128)
    k = GemmKernel(target=GFX942)
    k.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[2]), dtype=DataType.FP8, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[2], block_tile[1]), dtype=DataType.FP8, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(trans_a=True, trans_b=False).set_tiling(
        block_tile=block_tile, wave_group=(4, 1), wave_tiling=(4, 14)
    ).bind_atoms(mma=MFMA_F32_16x16x32_FP8()).set_workgroup_mapping(
        wgm=1, wgm_xcc=1
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        lds_pad_b=32,
        lds_block_size_per_pad_b=256,
        vwb=2,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    cfg, _ = k.to_gemm_solution_config()
    assert cfg.canonical_name.startswith("fp8gemm_tn_"), f"Unexpected canonical_name: {cfg.canonical_name}"
    asm = k.generate_assembly()
    assert "v_mfma_f32_16x16x32_fp8_fp8" in asm
    assert ".vgpr_count: 256" in asm

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = k.compile(tmpdir)
        assert ret == 0, "clang++ failed to compile FP8 kernel"
