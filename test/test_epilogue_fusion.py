import struct
import tempfile
import numpy as np
from generator.isa import GpuContext, Vgpr
from generator.atoms import MFMA_F32_16x16x16_F16
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.config import DataType
from generator.scheduler import SchedulingPolicy
from vm.gcn_virtual_machine import GcnVirtualMachine


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _u32_to_f32(u32: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u32 & 0xFFFFFFFF))[0]


def test_vm_activation_instructions():
    ctx = GpuContext()
    vm = GcnVirtualMachine(64, 64, 64)
    xs = np.linspace(-3.0, 3.0, 64, dtype=np.float32)
    for lane in range(64):
        vm.v[0][lane] = _f32_to_u32(xs[lane])  # relu input
        vm.v[1][lane] = _f32_to_u32(xs[lane])  # silu input
        vm.v[2][lane] = _f32_to_u32(xs[lane])  # gelu input

    # ReLU
    ctx.v_max_f32(Vgpr(0), 0.0, Vgpr(0))

    # SiLU: x / (1 + 2^(-log2(e) * x))
    ctx.v_mul_f32(Vgpr(3), -1.44269504, Vgpr(1))
    ctx.v_exp_f32(Vgpr(3), Vgpr(3))
    ctx.v_add_f32(Vgpr(3), 1.0, Vgpr(3))
    ctx.v_rcp_f32(Vgpr(3), Vgpr(3))
    ctx.v_mul_f32(Vgpr(1), Vgpr(1), Vgpr(3))

    # GELU: x / (1 + 2^(-1.702 * log2(e) * x))
    ctx.v_mul_f32(Vgpr(3), -2.45546696, Vgpr(2))
    ctx.v_exp_f32(Vgpr(3), Vgpr(3))
    ctx.v_add_f32(Vgpr(3), 1.0, Vgpr(3))
    ctx.v_rcp_f32(Vgpr(3), Vgpr(3))
    ctx.v_mul_f32(Vgpr(2), Vgpr(2), Vgpr(3))

    vm.run(ctx)

    relu_actual = np.array([_u32_to_f32(vm.v[0][i]) for i in range(64)], dtype=np.float32)
    silu_actual = np.array([_u32_to_f32(vm.v[1][i]) for i in range(64)], dtype=np.float32)
    gelu_actual = np.array([_u32_to_f32(vm.v[2][i]) for i in range(64)], dtype=np.float32)

    np.testing.assert_allclose(relu_actual, np.maximum(xs, 0.0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(silu_actual, xs / (1.0 + np.exp(-xs)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gelu_actual, xs / (1.0 + np.exp(-1.702 * xs)), rtol=1e-5, atol=1e-5)


def test_hgemm_256x224x64_epilogue_fusion_codegen_and_compile():
    block_tile = (256, 224, 64)
    for act, expected_inst in [("relu", "v_max_f32"), ("silu", "v_exp_f32"), ("gelu", "v_rcp_f32")]:
        k = GemmKernel(target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(block_tile[0], block_tile[2]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(block_tile[2], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
        ).set_transposes(trans_a=True, trans_b=False).set_tiling(
            block_tile=block_tile, wave_group=(4, 1), wave_tiling=(4, 14)
        ).bind_atoms(mma=MFMA_F32_16x16x16_F16()).set_schedule(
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
        ).set_epilogue(activation=act)

        cfg, _ = k.to_gemm_solution_config()
        assert cfg.canonical_name.endswith(f"_{act}")
        asm = k.generate_assembly()
        assert expected_inst in asm
        assert ".vgpr_count: 256" in asm

        with tempfile.TemporaryDirectory() as tmpdir:
            ret = k.compile(tmpdir)
            assert ret == 0, f"clang++ failed to compile fused {act} kernel"
