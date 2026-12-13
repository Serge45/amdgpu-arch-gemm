import struct
import tempfile
import numpy as np
from generator.isa import GpuContext, Vgpr, Sgpr
from generator.atoms import MFMA_F32_16x16x32_FP8
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.config import DataType
from generator.scheduler import SchedulingPolicy
from vm.gcn_virtual_machine import GcnVirtualMachine


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _u32_to_f32(u32: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u32 & 0xFFFFFFFF))[0]


def _f32_to_bf16_rne_u16(val: float) -> int:
    u = _f32_to_u32(val)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def test_vm_fp16_and_bf16_pack_unpack():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    rng = np.random.default_rng(77)
    x0 = rng.uniform(-5.0, 5.0, size=64).astype(np.float32)
    x1 = rng.uniform(-5.0, 5.0, size=64).astype(np.float32)

    for lane in range(64):
        vm.v[0][lane] = _f32_to_u32(x0[lane])
        vm.v[1][lane] = _f32_to_u32(x1[lane])

    # Pack FP16 -> v2, unpack lo -> v3, hi -> v4
    ctx.v_cvt_pkrtz_f16_f32(Vgpr(2), Vgpr(0), Vgpr(1))
    ctx.v_cvt_f32_f16(Vgpr(3), Vgpr(2))
    ctx.v_lshrrev_b32(Vgpr(4), 16, Vgpr(2))
    ctx.v_cvt_f32_f16(Vgpr(4), Vgpr(4))

    # Pack BF16 RNE using v_perm_b32 -> v5, unpack lo -> v6, hi -> v7
    ctx.s_mov_b32(Sgpr(0), 0x07060302)
    for idx in (0, 1):
        ctx.v_lshrrev_b32(Vgpr(8), 16, Vgpr(idx))
        ctx.v_and_b32(Vgpr(8), 1, Vgpr(8))
        ctx.v_add_u32(Vgpr(idx), 0x7FFF, Vgpr(idx))
        ctx.v_add_u32(Vgpr(idx), Vgpr(8), Vgpr(idx))
    ctx.v_perm_b32(Vgpr(5), Vgpr(1), Vgpr(0), Sgpr(0))
    ctx.v_lshlrev_b32(Vgpr(6), 16, Vgpr(5))
    ctx.v_and_b32(Vgpr(7), 0xFFFF0000, Vgpr(5))

    vm.run(ctx)

    fp16_lo = np.array([_u32_to_f32(vm.v[3][i]) for i in range(64)], dtype=np.float32)
    fp16_hi = np.array([_u32_to_f32(vm.v[4][i]) for i in range(64)], dtype=np.float32)
    np.testing.assert_allclose(fp16_lo, x0.astype(np.float16).astype(np.float32), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(fp16_hi, x1.astype(np.float16).astype(np.float32), rtol=1e-4, atol=1e-4)

    bf16_lo = np.array([_u32_to_f32(vm.v[6][i]) for i in range(64)], dtype=np.float32)
    bf16_hi = np.array([_u32_to_f32(vm.v[7][i]) for i in range(64)], dtype=np.float32)
    expected_bf16_lo = np.array([_u32_to_f32(_f32_to_bf16_rne_u16(v) << 16) for v in x0], dtype=np.float32)
    expected_bf16_hi = np.array([_u32_to_f32(_f32_to_bf16_rne_u16(v) << 16) for v in x1], dtype=np.float32)
    np.testing.assert_allclose(bf16_lo, expected_bf16_lo, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(bf16_hi, expected_bf16_hi, rtol=1e-6, atol=1e-6)


def test_fp8_output_fp16_bf16_codegen_and_compile():
    block_tile = (256, 224, 128)
    cases = [
        (DataType.FP16, "none", "_out_fp16", "v_cvt_pkrtz_f16_f32"),
        (DataType.BF16, "none", "_out_bf16", "v_perm_b32"),
        (DataType.BF16, "silu", "_out_bf16_silu", "v_exp_f32"),
    ]
    for cd_dt, act, suffix, expected_inst in cases:
        k = GemmKernel(target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(block_tile[0], block_tile[2]), dtype=DataType.FP8, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(block_tile[2], block_tile[1]), dtype=DataType.FP8, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=cd_dt, layout=LayoutType.COL_MAJOR),
        ).set_transposes(trans_a=True, trans_b=False).set_tiling(
            block_tile=block_tile, wave_group=(4, 1), wave_tiling=(4, 14)
        ).bind_atoms(mma=MFMA_F32_16x16x32_FP8()).set_workgroup_mapping(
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
        ).set_epilogue(activation=act)

        cfg, _ = k.to_gemm_solution_config()
        assert cfg.canonical_name.endswith(suffix), f"Unexpected canonical_name: {cfg.canonical_name}"
        asm = k.generate_assembly()
        assert expected_inst in asm
        assert "buffer_store_dwordx2" in asm
        assert ".vgpr_count: 256" in asm

        with tempfile.TemporaryDirectory() as tmpdir:
            ret = k.compile(tmpdir)
            assert ret == 0, f"clang++ failed to compile {cfg.canonical_name}"
