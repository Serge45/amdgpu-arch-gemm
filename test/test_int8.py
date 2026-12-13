import struct
import tempfile
import numpy as np
from generator.isa import GpuContext, Vgpr, VgprRange, AccVgprRange
from generator.atoms import MFMA_I32_16x16x32_I8, MFMA_I32_32x32x16_I8
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.config import DataType
from generator.scheduler import SchedulingPolicy
from vm.gcn_virtual_machine import GcnVirtualMachine


def _u32_to_i32(u32: int) -> int:
    u = u32 & 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


def _u32_to_f32(u32: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u32 & 0xFFFFFFFF))[0]


def test_vm_mfma_16x16x32_i8_and_cvt():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(601)
    a_i8 = rng.integers(-64, 64, size=(16, 32), dtype=np.int8)
    b_i8 = rng.integers(-64, 64, size=(32, 16), dtype=np.int8)
    expected = a_i8.astype(np.int32) @ b_i8.astype(np.int32)

    for lane in range(64):
        rc = lane % 16
        k_base = (lane // 16) * 8
        for r_idx in range(2):
            word_a = 0
            word_b = 0
            for byte_i in range(4):
                word_a |= (int(a_i8[rc, k_base + r_idx * 4 + byte_i]) & 0xFF) << (byte_i * 8)
                word_b |= (int(b_i8[k_base + r_idx * 4 + byte_i, rc]) & 0xFF) << (byte_i * 8)
            vm.v[r_idx][lane] = word_a
            vm.v[2 + r_idx][lane] = word_b
        for acc_idx in range(4):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_i32_16x16x32_i8(AccVgprRange(0, 4), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 4))
    ctx.v_accvgpr_read_b32(Vgpr(10), AccVgprRange(0, 4).split()[0])
    ctx.v_cvt_f32_i32(Vgpr(11), Vgpr(10))
    vm.run(ctx)

    for col in range(16):
        for row in range(16):
            acc_idx = row % 4
            lane_idx = (col % 16) + (row // 4) * 16
            got = _u32_to_i32(vm.a[acc_idx][lane_idx])
            assert got == int(expected[row, col])

    # Check v_cvt_f32_i32 for row=0, col=lane%16
    for lane in range(16):
        assert _u32_to_f32(vm.v[11][lane]) == float(expected[0, lane])


def test_vm_mfma_32x32x16_i8():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(602)
    a_i8 = rng.integers(-64, 64, size=(32, 16), dtype=np.int8)
    b_i8 = rng.integers(-64, 64, size=(16, 32), dtype=np.int8)
    expected = a_i8.astype(np.int32) @ b_i8.astype(np.int32)

    for lane in range(64):
        rc = lane % 32
        k_base = (lane // 32) * 8
        for r_idx in range(2):
            word_a = 0
            word_b = 0
            for byte_i in range(4):
                word_a |= (int(a_i8[rc, k_base + r_idx * 4 + byte_i]) & 0xFF) << (byte_i * 8)
                word_b |= (int(b_i8[k_base + r_idx * 4 + byte_i, rc]) & 0xFF) << (byte_i * 8)
            vm.v[r_idx][lane] = word_a
            vm.v[2 + r_idx][lane] = word_b
        for acc_idx in range(16):
            vm.a[acc_idx][lane] = 0

    ctx.v_mfma_i32_32x32x16_i8(AccVgprRange(0, 16), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 16))
    vm.run(ctx)

    for col in range(32):
        for row in range(32):
            acc_idx = row % 4 + (row // 8) * 4
            lane_idx = (col % 32) + ((row % 8) // 4) * 32
            got = _u32_to_i32(vm.a[acc_idx][lane_idx])
            assert got == int(expected[row, col])


def test_int8_256x224x128_codegen_and_compile():
    block_tile = (256, 224, 128)
    for cd_dt, suffix, extra_inst in [
        (DataType.INT32, "_out_i32", "v_mfma_i32_16x16x32_i8"),
        (DataType.BF16, "_out_bf16", "v_cvt_f32_i32"),
    ]:
        k = GemmKernel(target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(block_tile[0], block_tile[2]), dtype=DataType.INT8, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(block_tile[2], block_tile[1]), dtype=DataType.INT8, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=cd_dt, layout=LayoutType.COL_MAJOR),
        ).set_transposes(trans_a=True, trans_b=False).set_tiling(
            block_tile=block_tile, wave_group=(4, 1), wave_tiling=(4, 14)
        ).bind_atoms(mma=MFMA_I32_16x16x32_I8()).set_workgroup_mapping(
            wgm=2, wgm_xcc=8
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
        assert cfg.canonical_name.startswith("i8gemm_tn_")
        assert cfg.canonical_name.endswith(suffix)
        asm = k.generate_assembly()
        assert "v_mfma_i32_16x16x32_i8" in asm
        assert extra_inst in asm
        assert ".vgpr_count: 256" in asm

        with tempfile.TemporaryDirectory() as tmpdir:
            ret = k.compile(tmpdir)
            assert ret == 0, f"clang++ failed to compile INT8 ({suffix})"
