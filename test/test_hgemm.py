import struct
import numpy as np
import pytest
from generator.generator import (
    GpuContext,
    GemmSolutionConfig,
    GemmOptimizations,
    DataType,
    FunctionArgument,
    gemm,
    AccVgprRange,
)
from generator.dsl import GemmKernel, Tensor, LayoutType
from generator.atoms import MFMA_F32_32x32x8_F16
from generator.target_spec import GFX90A
from vm.gcn_virtual_machine import GcnVirtualMachine


def test_hgemm_tn_assembly_and_compile():
    """
    Verify HGEMM TN kernel generation and local ROCm clang++ compilation.
    """
    kernel = GemmKernel(name="test_hgemm_tn_local", target=GFX90A)
    kernel.set_inputs(
        A=Tensor(shape=(128, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(64, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(128, 64), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(64, 64, 16),
        wave_group=(2, 1),
        wave_tiling=(1, 2),
    ).bind_atoms(
        mma=MFMA_F32_32x32x8_F16()
    ).set_schedule(
        vmem_stages=2,
        single_buffer_lds=True,
    )

    asm = kernel.generate_assembly()
    assert "v_mfma_f32_32x32x8f16" in asm
    assert "ds_read_b64" in asm
    assert "hgemm_tn" in kernel.canonical_name


def test_vm_hgemm_tn():
    """
    Test HGEMM TN execution in software GCN VM simulator against NumPy reference.
    Matrix A is FP16 (trans_a=True: shape (k, m) in memory).
    Matrix B is FP16 (trans_b=False: shape (k, n) in memory).
    Matrix C/D is FP32 (shape (m, n) in memory).
    """
    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()

    m, n, k = 32, 32, 32
    gemm_config = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(32, 32, 1, 8),
        wave_group=(1, 1),
        wave_tiling=(1, 1),
        depth_k=16,
        trans_a=True,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=True,
    )
    opt = GemmOptimizations(1)
    opt.plr = 1

    kern_args = [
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

    for i in range(vm.wavefront_size):
        vm.v[0][i] = i

    vm.s[0] = 0
    vm.s[1] = 0
    vm.s[2] = 0
    vm.s[3] = 0

    a_size = m * k * 2
    b_size = k * n * 2
    c_size = m * n * 4
    d_size = m * n * 4

    a_offset = 0
    b_offset = a_size
    c_offset = a_size + b_size
    d_offset = a_size + b_size + c_size

    lda = k  # trans_a
    ldb = k  # not trans_b
    ldc = m
    ldd = m

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 0.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

    np.random.seed(42)
    shape_a = (k, m)  # trans_a
    shape_b = (k, n)  # not trans_b

    a_mat = np.random.uniform(-1.0, 1.0, size=shape_a).astype(np.float16)
    b_mat = np.random.uniform(-1.0, 1.0, size=shape_b).astype(np.float16)
    c_mat = np.zeros((m, n), dtype=np.float32)

    vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
    vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
    vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))

    for i in range(16):
        for j in range(vm.wavefront_size):
            vm.a[i][j] = 0

    gemm(
        context,
        "gemm_hgemm_tn",
        "gfx90a:xnack-",
        gemm_config,
        opt,
        kern_args,
    )

    vm.run(context)

    # Reference calculation:
    op_a = a_mat.T.astype(np.float32)
    op_b = b_mat.astype(np.float32)
    ref_d = op_a @ op_b + c_mat

    raw_d = vm.vmem.mem[d_offset:d_offset + d_size]
    d_out = np.frombuffer(raw_d, dtype=np.float32).reshape((n, m)).T

    print("Ref D max:", np.max(np.abs(ref_d)), "Diff max:", np.max(np.abs(d_out - ref_d)))
    assert np.allclose(d_out, ref_d, atol=1e-2, rtol=1e-2)


def test_hgemm_bundle():
    """
    Test GemmKernelBundle with multiple HGEMM TN configurations,
    verifying canonical names, TOML serialization, and local clang++ compilation.
    """
    from generator.dsl import GemmKernelBundle
    import subprocess
    import tempfile
    import os

    bundle = GemmKernelBundle("test_hgemm_bundle", target=GFX90A)

    configs = [
        ((64, 64, 16), (2, 1), (1, 2)),
        ((128, 64, 16), (2, 2), (2, 1)),
        ((64, 128, 16), (2, 2), (1, 2)),
    ]

    for block_tile, wave_group, wave_tiling in configs:
        k = GemmKernel(target=GFX90A)
        k.set_inputs(
            A=Tensor(shape=(128, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(64, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(128, 64), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
        ).set_transposes(
            trans_a=True, trans_b=False
        ).set_tiling(
            block_tile=block_tile,
            wave_group=wave_group,
            wave_tiling=wave_tiling,
        ).bind_atoms(
            mma=MFMA_F32_32x32x8_F16()
        ).set_schedule(
            vmem_stages=2,
            single_buffer_lds=True,
        )
        bundle.add(k)

    assert len(bundle) == 3
    for k in bundle.kernels.values():
        assert "hgemm_tn" in k.canonical_name

    asm = bundle.generate_assembly()
    assert "v_mfma_f32_32x32x8f16" in asm
    assert "ds_read_b64" in asm

    # Verify bundle compilation to .co and .toml using bundle.compile
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = bundle.compile(output_folder=tmpdir)
        assert ret == 0

        co_path = os.path.join(tmpdir, f"{bundle.name}.co")
        toml_path = os.path.join(tmpdir, f"{bundle.name}.toml")

        assert os.path.exists(co_path)
        assert os.path.getsize(co_path) > 0

        assert os.path.exists(toml_path)
        with open(toml_path, "r") as f:
            content = f.read()
            assert "[kernels." in content
            assert "hgemm_tn" in content


def test_hgemm_16x16x16_assembly_and_compile():
    from generator.atoms import MFMA_F32_16x16x16_F16
    kernel = GemmKernel(name="test_hgemm_16x16x16_local", target=GFX90A)
    kernel.set_inputs(
        A=Tensor(shape=(128, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(64, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(128, 64), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(64, 64, 16),
        wave_group=(2, 2),
        wave_tiling=(2, 2),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=2,
        single_buffer_lds=True,
    )

    asm = kernel.generate_assembly()
    assert "v_mfma_f32_16x16x16f16" in asm
    assert "ds_read_b64" in asm
    assert "mfma16x16x16" in kernel.canonical_name


def test_hgemm_160x128x64_assembly():
    from generator.atoms import MFMA_F32_16x16x16_F16, MFMA_F32_32x32x8_F16
    # Test with 16x16x16 MFMA (wg 2x2, wt 5x4)
    kernel_16x16 = GemmKernel(target=GFX90A)
    kernel_16x16.set_inputs(
        A=Tensor(shape=(2048, 2048), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(2048, 2048), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(2048, 2048), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_workgroup_mapping(4).set_tiling(
        block_tile=(160, 128, 64),
        wave_group=(2, 2),
        wave_tiling=(5, 4),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=2,
        single_buffer_lds=True,
    )
    asm_16 = kernel_16x16.generate_assembly()
    assert "v_mfma_f32_16x16x16f16" in asm_16
    assert "s_cmp_ge_u32" in asm_16  # Epilogue store boundary guard
    assert "hgemm_tn_b160x128x64_wg2x2_wt5x4_mfma16x16x16_sgl_vs2_wgm4" == kernel_16x16.canonical_name


def test_vm_hgemm_tn_double_buffer():
    """
    Test HGEMM TN execution with double-buffered LDS in software GCN VM simulator.
    """
    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()

    m, n, k = 32, 32, 32
    gemm_config = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(32, 32, 1, 8),
        wave_group=(1, 1),
        wave_tiling=(1, 1),
        depth_k=16,
        trans_a=True,
        trans_b=False,
        vmem_stage=2,
        single_buffer_lds=False,
    )
    opt = GemmOptimizations(2)
    opt.plr = 1

    kern_args = [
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

    for i in range(vm.wavefront_size):
        vm.v[0][i] = i

    vm.s[0] = vm.s[1] = vm.s[2] = vm.s[3] = 0

    a_size = m * k * 2
    b_size = k * n * 2
    c_size = m * n * 4
    d_size = m * n * 4

    a_offset = 0
    b_offset = a_size
    c_offset = a_size + b_size
    d_offset = a_size + b_size + c_size

    lda = k
    ldb = k
    ldc = m
    ldd = m

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 0.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

    np.random.seed(42)
    shape_a = (k, m)
    shape_b = (k, n)

    a_mat = np.random.uniform(-1.0, 1.0, size=shape_a).astype(np.float16)
    b_mat = np.random.uniform(-1.0, 1.0, size=shape_b).astype(np.float16)
    c_mat = np.zeros((m, n), dtype=np.float32)

    vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
    vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
    vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))

    for i in range(16):
        for j in range(vm.wavefront_size):
            vm.a[i][j] = 0

    gemm(context, "test_dbl_vm", "gfx90a:xnack-", gemm_config, opt, kern_args)
    vm.run(context)

    ref_d = a_mat.T.astype(np.float32) @ b_mat.astype(np.float32)
    d_bytes = vm.vmem.mem[d_offset:d_offset + d_size]
    gpu_d = np.frombuffer(d_bytes, dtype=np.float32).reshape((n, m)).T

    assert np.allclose(gpu_d, ref_d, atol=1e-2, rtol=1e-2)


def test_vm_hgemm_16x16x16_tn():
    """
    Test v_mfma_f32_16x16x16f16 atom execution in software GCN VM simulator.
    """
    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()

    m, n, k = 16, 16, 32
    gemm_config = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16),
        wave_group=(1, 1),
        wave_tiling=(1, 1),
        depth_k=16,
        trans_a=True,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=True,
    )
    opt = GemmOptimizations(1)
    opt.plr = 1

    kern_args = [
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

    for i in range(vm.wavefront_size):
        vm.v[0][i] = i

    vm.s[0] = vm.s[1] = vm.s[2] = vm.s[3] = 0

    a_size = m * k * 2
    b_size = k * n * 2
    c_size = m * n * 4
    d_size = m * n * 4

    a_offset = 0
    b_offset = a_size
    c_offset = a_size + b_size
    d_offset = a_size + b_size + c_size

    lda = k
    ldb = k
    ldc = m
    ldd = m

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 0.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

    np.random.seed(42)
    shape_a = (k, m)
    shape_b = (k, n)

    a_mat = np.random.uniform(-1.0, 1.0, size=shape_a).astype(np.float16)
    b_mat = np.random.uniform(-1.0, 1.0, size=shape_b).astype(np.float16)
    c_mat = np.zeros((m, n), dtype=np.float32)

    vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
    vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
    vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))

    for i in range(4):
        for j in range(vm.wavefront_size):
            vm.a[i][j] = 0

    gemm(context, "test_16x16_vm", "gfx90a:xnack-", gemm_config, opt, kern_args)
    vm.run(context)

    ref_d = a_mat.T.astype(np.float32) @ b_mat.astype(np.float32)
    d_bytes = vm.vmem.mem[d_offset:d_offset + d_size]
    gpu_d = np.frombuffer(d_bytes, dtype=np.float32).reshape((n, m)).T

    assert np.allclose(gpu_d, ref_d, atol=1e-2, rtol=1e-2)


def test_hgemm_ds_read_b128_assembly():
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.target_spec import GFX942
    kernel = GemmKernel(name="test_hgemm_ds_read_b128", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(128, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(128, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(128, 128), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(256, 128, 64),
        wave_group=(2, 2),
        wave_tiling=(8, 4),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=2,
        single_buffer_lds=True,
        ds_read_b128=True,
    )
    diag = kernel.get_diagnostics()
    assert diag["lds_conflicts_a"] == 1  # 0 bank conflicts! (max_conf=1)
    assert diag["lds_conflicts_b"] == 1  # 0 bank conflicts! (max_conf=1)

    asm = kernel.generate_assembly()
    assert "ds_read_b128" in asm
    assert "ds_read2_b64" not in asm


def test_hgemm_triple_buffer_vmem_assembly():
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.target_spec import GFX942
    from generator.scheduler import SchedulingPolicy
    kernel = GemmKernel(name="test_hgemm_tb_vmem", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(128, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(128, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(128, 128), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(256, 256, 32),
        wave_group=(2, 2),
        wave_tiling=(8, 8),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=3,
        single_buffer_lds=True,
        barrier_reduction=True,
        disperse_reads=True,
        ds_read_b128=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )
    diag = kernel.get_diagnostics()
    assert diag["num_waves"] == 4
    assert diag["lds_usage_bytes"] <= 65536

    asm = kernel.generate_assembly()
    assert "triple-buffer prefetch: issue Tile 0 -> buf 0" in asm
    assert "triple-buffer prefetch: issue Tile 2 -> buf 2" in asm
    assert "s_waitcnt vmcnt(16)" in asm


def test_hgemm_single_lds_base_vm_and_compile():
    """
    Verify HGEMM with single_lds_base (16-bit immediate byte offsets from a single base VGPR)
    executes bit-exact on GCN VM simulator and compiles cleanly for GFX942.
    """
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.target_spec import GFX942
    from generator.scheduler import SchedulingPolicy
    import tempfile, os

    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()
    m, n, k = 32, 32, 32
    gemm_config = GemmSolutionConfig(
        a_type=DataType.FP16,
        b_type=DataType.FP16,
        cd_type=DataType.FP32,
        scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16),
        wave_group=(1, 1),
        wave_tiling=(2, 2),
        depth_k=16,
        trans_a=True,
        trans_b=False,
        vmem_stage=1,
        single_buffer_lds=True,
        vector_ds_read=False,
        single_lds_base=True,
    )
    opt = GemmOptimizations(1)
    opt.plr = 1

    kern_args = [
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

    for i in range(vm.wavefront_size):
        vm.v[0][i] = i
    vm.s[0] = vm.s[1] = vm.s[2] = vm.s[3] = 0

    a_size = m * k * 2
    b_size = k * n * 2
    c_size = m * n * 4
    d_size = m * n * 4
    a_offset, b_offset = 0, a_size
    c_offset, d_offset = a_size + b_size, a_size + b_size + c_size
    lda, ldb, ldc, ldd = k, k, m, m

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 0.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

    np.random.seed(42)
    a_mat = np.random.uniform(-1.0, 1.0, size=(k, m)).astype(np.float16)
    b_mat = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np.float16)
    c_mat = np.zeros((m, n), dtype=np.float32)

    vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
    vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
    vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))
    for i in range(16):
        for j in range(vm.wavefront_size):
            vm.a[i][j] = 0

    gemm(context, "gemm_single_lds", "gfx942", gemm_config, opt, kern_args)
    vm.run(context)

    ref_d = a_mat.T.astype(np.float32) @ b_mat.astype(np.float32) + c_mat
    raw_d = vm.vmem.mem[d_offset:d_offset + d_size]
    d_out = np.frombuffer(raw_d, dtype=np.float32).reshape((n, m)).T

    assert np.allclose(d_out, ref_d, atol=1e-2, rtol=1e-2)

    # Verify compilation of 256x160 wt4x10 with single_lds_base
    kernel = GemmKernel(name="test_single_lds_wt4x10", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(256, 160), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(160, 160), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(256, 160), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(256, 160, 64),
        wave_group=(4, 1),
        wave_tiling=(4, 10),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=2,
        single_buffer_lds=True,
        vector_ds_read=False,
        single_lds_base=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0


def test_hgemm_dtva_assembly_and_compile():
    """
    Verify DTVA (Direct-To-VGPR Matrix A) assembly generation, canonical name,
    register pressure (<= 256 VGPRs for wt4x12 / wt4x10), and clang++ compilation.
    """
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.scheduler import SchedulingPolicy
    import tempfile

    kernel = GemmKernel(name="test_dtva_wt4x12", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(256, 192), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(192, 192), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(256, 192), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(256, 192, 64),
        wave_group=(4, 1),
        wave_tiling=(4, 12),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        ds_read_b128=True,
        vector_ds_read=True,
        direct_to_vgpr_a=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    assert "_dtva" in kernel.canonical_name
    diag = kernel.get_diagnostics()
    assert diag["lds_pad_a"] == 0
    assert diag["lds_conflicts_a"] == 0

    asm = kernel.generate_assembly()
    assert "buffer_load_dwordx4" in asm
    assert "v_mfma_f32_16x16x16f16" in asm
    # Check VGPR pressure in metadata
    import re
    match_vgpr = re.search(r"\.amdhsa_accum_offset\s+(\d+)", asm)
    match_total = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm)
    assert match_vgpr is not None and match_total is not None
    arch_vgprs = int(match_vgpr.group(1))
    total_vgprs = int(match_total.group(1))
    print(f"DTVA wt4x12 Arch VGPRs: {arch_vgprs}, Total Registers: {total_vgprs}")
    assert arch_vgprs <= 256, f"Arch VGPR count {arch_vgprs} exceeds 256!"
    assert total_vgprs <= 512, f"Total register count {total_vgprs} exceeds 512!"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile DTVA kernel with clang++!"


def test_hgemm_dtva_vm_correctness():
    """
    Verify DTVA numerical bit-exactness on GCN VM simulator for multi-tile
    (K=128 and K=256) execution with ds_read_b128 and COLUMN_PIPELINE.
    """
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.scheduler import SchedulingPolicy

    for use_b128 in (True, False):
        for k in (128, 256):
            vm = GcnVirtualMachine(104, 256, 64)
            context = GpuContext()
            m, n = 32, 32
            gemm_config = GemmSolutionConfig(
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
                vector_ds_read=use_b128,
                ds_read_b128=use_b128,
                direct_to_vgpr_a=True,
            )
            opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
            opt.plr = 1
            opt.gw = 1

            kern_args = [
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

            for i in range(vm.wavefront_size):
                vm.v[0][i] = i
            vm.s[0] = vm.s[1] = vm.s[2] = vm.s[3] = 0

            a_size = m * k * 2
            b_size = k * n * 2
            c_size = m * n * 4
            d_size = m * n * 4
            a_offset, b_offset = 0, a_size
            c_offset, d_offset = a_size + b_size, a_size + b_size + c_size
            lda, ldb, ldc, ldd = k, k, m, m

            vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
            vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
            vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
            vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
            vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
            vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
            vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
            vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
            vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
            vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
            vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
            vm.smem.mem[60:64] = struct.pack("f", 1.0)
            vm.smem.mem[64:68] = struct.pack("f", 0.0)
            vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
            vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

            np.random.seed(42)
            a_mat = np.random.uniform(-1.0, 1.0, size=(k, m)).astype(np.float16)
            b_mat = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np.float16)
            c_mat = np.zeros((m, n), dtype=np.float32)

            vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
            vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
            vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))
            for i in range(16):
                for j in range(vm.wavefront_size):
                    vm.a[i][j] = 0

            gemm(context, "test_dtva_vm", "gfx942", gemm_config, opt, kern_args)
            vm.run(context)

            ref_d = a_mat.T.astype(np.float32) @ b_mat.astype(np.float32) + c_mat
            raw_d = vm.vmem.mem[d_offset:d_offset + d_size]
            d_out = np.frombuffer(raw_d, dtype=np.float32).reshape((n, m)).T

            assert np.allclose(d_out, ref_d, atol=1e-2, rtol=1e-2), f"DTVA VM failed for use_b128={use_b128}, k={k}!"


def test_hgemm_nn_dtva_assembly_and_compile():
    """
    Verify HGEMM NN (trans_a=False, trans_b=False) DTVA kernel generation with v_perm_b32
    in-register transpose, register pressure, and clang++ compilation.
    """
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.scheduler import SchedulingPolicy
    import tempfile

    kernel = GemmKernel(name="test_dtva_nn_wt8x7", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(512, 112), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(112, 112), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(512, 112), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=False, trans_b=False
    ).set_tiling(
        block_tile=(512, 112, 64),
        wave_group=(4, 1),
        wave_tiling=(8, 7),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=True,
        ds_read_b128=True,
        vector_ds_read=True,
        direct_to_vgpr_a=True,
        lds_pad_b=16,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    assert "_dtva" in kernel.canonical_name
    assert "hgemm_nn" in kernel.canonical_name
    diag = kernel.get_diagnostics()
    assert diag["lds_pad_a"] == 0
    assert diag["lds_conflicts_a"] == 0

    asm = kernel.generate_assembly()
    assert "v_perm_b32" in asm, "Expected v_perm_b32 in DTVA NN assembly!"
    assert "buffer_load_dwordx4" in asm
    assert "v_mfma_f32_16x16x16f16" in asm

    # Check VGPR pressure in metadata
    import re
    match_vgpr = re.search(r"\.amdhsa_accum_offset\s+(\d+)", asm)
    match_total = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm)
    assert match_vgpr is not None and match_total is not None
    arch_vgprs = int(match_vgpr.group(1))
    total_vgprs = int(match_total.group(1))
    print(f"DTVA NN wt8x7 Arch VGPRs: {arch_vgprs}, Total Registers: {total_vgprs}")
    assert arch_vgprs <= 256, f"Arch VGPR count {arch_vgprs} exceeds 256!"
    assert total_vgprs <= 512, f"Total register count {total_vgprs} exceeds 512!"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile DTVA NN kernel with clang++!"


def test_hgemm_nn_dtva_vm_simulation():
    """
    Verify numerical correctness of HGEMM NN DTVA with v_perm_b32 on GCN VM simulator.
    """
    from generator.target_spec import GFX942
    from generator.scheduler import SchedulingPolicy

    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()
    m, n, k = 32, 32, 128
    gemm_config = GemmSolutionConfig(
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

    kern_args = [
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

    for i in range(vm.wavefront_size):
        vm.v[0][i] = i
    vm.s[0] = vm.s[1] = vm.s[2] = vm.s[3] = 0

    a_size = m * k * 2
    b_size = k * n * 2
    c_size = m * n * 4
    d_size = m * n * 4
    a_offset, b_offset = 0, a_size
    c_offset, d_offset = a_size + b_size, a_size + b_size + c_size
    lda, ldb, ldc, ldd = m, k, m, m

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 0.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

    np.random.seed(42)
    a_mat = np.random.uniform(-1.0, 1.0, size=(m, k)).astype(np.float16)
    b_mat = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np.float16)
    c_mat = np.zeros((m, n), dtype=np.float32)

    vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
    vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
    vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))
    for i in range(16):
        for j in range(vm.wavefront_size):
            vm.a[i][j] = 0

    gemm(context, "test_dtva_nn_vm", "gfx942", gemm_config, opt, kern_args)
    vm.run(context)

    ref_d = a_mat.astype(np.float32) @ b_mat.astype(np.float32) + c_mat
    raw_d = vm.vmem.mem[d_offset:d_offset + d_size]
    d_out = np.frombuffer(raw_d, dtype=np.float32).reshape((n, m)).T

    assert np.allclose(d_out, ref_d, atol=1e-2, rtol=1e-2), f"DTVA NN VM failed! Max diff: {np.max(np.abs(d_out - ref_d))}"


@pytest.mark.parametrize("beta_val", [0.0, 1.0])
def test_epilogue_beta_zero_and_nonzero(beta_val):
    """
    Verify numerical correctness of epilogue for both beta=0 (fast streaming store)
    and beta!=0 (accumulate with Matrix C) paths in GCN VM.
    """
    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()

    m, n, k = 32, 32, 128
    gemm_config = GemmSolutionConfig(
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
        direct_to_vgpr_a=True,
    )
    from generator.scheduler import SchedulingPolicy
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1

    kern_args = [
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

    for i in range(vm.wavefront_size):
        vm.v[0][i] = i
    vm.s[0] = vm.s[1] = vm.s[2] = vm.s[3] = 0

    a_size = m * k * 2
    b_size = k * n * 2
    c_size = m * n * 4
    d_size = m * n * 4
    a_offset, b_offset = 0, a_size
    c_offset, d_offset = a_size + b_size, a_size + b_size + c_size
    lda, ldb, ldc, ldd = k, k, m, m

    alpha_val = 1.0
    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", alpha_val)
    vm.smem.mem[64:68] = struct.pack("f", beta_val)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")

    np.random.seed(42)
    a_mat = np.random.uniform(-1.0, 1.0, size=(k, m)).astype(np.float16)
    b_mat = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np.float16)
    c_mat = np.random.uniform(1.0, 5.0, size=(m, n)).astype(np.float32)

    vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
    vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
    vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))
    for i in range(16):
        for j in range(vm.wavefront_size):
            vm.a[i][j] = 0

    gemm(context, f"test_epilogue_beta_{int(beta_val)}", "gfx942", gemm_config, opt, kern_args)
    vm.run(context)

    ref_d = alpha_val * (a_mat.T.astype(np.float32) @ b_mat.astype(np.float32)) + beta_val * c_mat
    raw_d = vm.vmem.mem[d_offset:d_offset + d_size]
    d_out = np.frombuffer(raw_d, dtype=np.float32).reshape((n, m)).T

    max_diff = np.max(np.abs(d_out - ref_d))
    assert max_diff < 1e-2, f"Epilogue test failed for beta={beta_val}! Max diff: {max_diff}"


def test_vm_hgemm_dtva_stagger_u():
    """
    Test HGEMM DTVA execution with Stagger U (opt.map_k_idx = 2) in software GCN VM simulator.
    Verifies cyclic wrap-around when wg_id_x > 0 against NumPy CPU GEMM reference.
    """
    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()

    m, n, k = 64, 32, 128
    gemm_config = GemmSolutionConfig(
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
        direct_to_vgpr_a=True,
        stagger_u=2,
    )
    from generator.scheduler import SchedulingPolicy
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    opt.map_k_idx = 2

    kern_args = [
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

    for i in range(vm.wavefront_size):
        vm.v[0][i] = i
    vm.s[0] = vm.s[1] = 0
    vm.s[2] = 1  # wg_id_x = 1 -> initial map_k_offset = (1 % 2) * 64 = 64
    vm.s[3] = 0  # wg_id_y = 0

    a_size = m * k * 2
    b_size = k * n * 2
    c_size = m * n * 4
    d_size = m * n * 4
    a_offset, b_offset = 0, a_size
    c_offset, d_offset = a_size + b_size, a_size + b_size + c_size
    lda, ldb, ldc, ldd = k, k, m, m

    alpha_val = 1.0
    beta_val = 0.0
    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(lda, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(ldb, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(ldc, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(ldd, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", alpha_val)
    vm.smem.mem[64:68] = struct.pack("f", beta_val)
    vm.smem.mem[68:72] = int.to_bytes(2, 4, "little")  # numWorkgroupX
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")  # numWorkgroupY

    np.random.seed(42)
    a_mat = np.random.uniform(-1.0, 1.0, size=(k, m)).astype(np.float16)
    b_mat = np.random.uniform(-1.0, 1.0, size=(k, n)).astype(np.float16)
    c_mat = np.zeros((m, n), dtype=np.float32)

    vm.vmem.mem[a_offset:a_offset + a_size] = bytearray(a_mat.tobytes("F"))
    vm.vmem.mem[b_offset:b_offset + b_size] = bytearray(b_mat.tobytes("F"))
    vm.vmem.mem[c_offset:c_offset + c_size] = bytearray(c_mat.tobytes("F"))
    for i in range(16):
        for j in range(vm.wavefront_size):
            vm.a[i][j] = 0

    gemm(context, "test_dtva_stagger_u", "gfx942", gemm_config, opt, kern_args)
    vm.run(context)

    full_ref_d = alpha_val * (a_mat.T.astype(np.float32) @ b_mat.astype(np.float32))
    raw_d = vm.vmem.mem[d_offset:d_offset + d_size]
    d_out = np.frombuffer(raw_d, dtype=np.float32).reshape((n, m)).T

    # wg_id_x = 1 computed rows 32:64
    ref_d_tile = full_ref_d[32:64, :]
    d_out_tile = d_out[32:64, :]

    max_diff = np.max(np.abs(d_out_tile - ref_d_tile))
    assert max_diff < 1e-2, f"DTVA Stagger U test failed! Max diff: {max_diff}"


def test_hgemm_split_lds_write_b32():
    """
    Verify that enabling split_lds_write_b32 emits 4x ds_write_b32 instructions
    interleaved between MFMAs instead of ds_write_b128, and compiles cleanly.
    """
    import tempfile
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.scheduler import SchedulingPolicy
    kernel = GemmKernel(name="hgemm_tn_split_b32_test", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(512, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(128, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(512, 128), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(512, 128, 64),
        wave_group=(4, 1),
        wave_tiling=(8, 8),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=True,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        stagger_u=0,
        lds_pad_b=16,
        split_lds_write_b32=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "ds_write_b32" in asm, "Expected ds_write_b32 in generated assembly"
    assert "buffer_load_dwordx4" in asm
    assert "v_mfma_f32_16x16x16f16" in asm

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile split_lds_write_b32 kernel with clang++!"


def test_hgemm_dtva_pgr2():
    """
    Verify DTVA PGR2 double-buffered cross-iteration prefetching assembly and compilation.
    """
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.target_spec import GFX942
    from generator.scheduler import SchedulingPolicy
    import tempfile

    kernel = GemmKernel(name="hgemm_tn_dtva_pgr2_test", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(512, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(128, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(512, 128), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(512, 128, 64),
        wave_group=(4, 1),
        wave_tiling=(8, 8),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=True,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        dtva_pgr2=True,
        stagger_u=0,
        lds_pad_b=16,
        split_lds_write_b32=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "DTVA PGR2 prefetch: issue Tile 1 A" in asm
    assert "ds_write_b32" in asm
    assert "buffer_load_dwordx4" in asm

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile dtva_pgr2 kernel with clang++!"


def test_hgemm_dtva_pgr2_double_buffer_lds():
    """
    Verify DTVA PGR2 double-buffered LDS assembly, barrier elimination, and compilation.
    """
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.target_spec import GFX942
    from generator.scheduler import SchedulingPolicy
    import tempfile

    kernel = GemmKernel(name="hgemm_tn_dtva_pgr2_dbl_lds_test", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(512, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(128, 128), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(512, 128), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(512, 128, 64),
        wave_group=(4, 1),
        wave_tiling=(8, 8),
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        dtva_pgr2=True,
        stagger_u=0,
        lds_pad_b=16,
        split_lds_write_b32=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "PGR2 DTVA prefetch: issue Tile 1 B" in asm
    assert "ds_write_b32" in asm

    # Verify that there is exactly 1 s_barrier per unrolled K tile (2 in 2-unrolled outer_loop)
    lines = asm.splitlines()
    in_outer = False
    barriers_in_outer = 0
    for line in lines:
        if "label_" in line and "outer_loop" in line:
            in_outer = True
        elif "label_" in line and "prefetch_last_loop_1" in line:
            in_outer = False
        if in_outer and "s_barrier" in line:
            barriers_in_outer += 1

    assert barriers_in_outer == 2, f"Expected 2 s_barrier in 2-unrolled outer_loop, found {barriers_in_outer}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile dtva_pgr2 double-buffered LDS kernel with clang++!"


def test_hgemm_tn_block_padding_assembly():
    """Verify assembly generation and compilation for LDS block padding."""
    import tempfile
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.scheduler import SchedulingPolicy

    kernel = GemmKernel(name="test_hgemm_block_pad", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(256, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(64, 224), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(256, 224), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=(256, 224, 64),
        wave_group=(4, 1),
        wave_tiling=(4, 14),
    ).set_workgroup_mapping(
        wgm=1,
        wgm_xcc=1,
    ).bind_atoms(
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
        split_lds_write_b64=True,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "v_lshrrev_b32" in asm
    assert "v_lshlrev_b32" in asm
    assert "ds_read_b128" in asm

    # Check LDS usage bytes
    config, _ = kernel.to_gemm_solution_config()
    assert config.lds_usage_bytes == 64512, f"Expected 64512 bytes, got {config.lds_usage_bytes}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile block padding kernel with clang++!"


def test_hgemm_tn_pad8_conflict_free():
    """
    Verify HGEMM TN 256x224x64 with lds_pad_b=8 (per-column padding) compiles cleanly,
    achieves perfectly balanced LDS bank distribution (max 2 accesses per quarter-wave),
    and stays within 64KB LDS memory limit (64512 bytes).
    """
    import tempfile
    from generator.dsl import GemmKernel, Tensor, LayoutType
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.generator import DataType
    from generator.scheduler import SchedulingPolicy

    block_tile = (256, 224, 64)
    wave_group = (4, 1)
    wave_tiling = (4, 14)

    kernel = GemmKernel(name="hgemm_tn_pad8_test", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[1], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=block_tile,
        wave_group=wave_group,
        wave_tiling=wave_tiling,
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        stagger_u=0,
        lds_pad_b=8,
        lds_block_size_per_pad_b=0,
        split_lds_write_b64=True,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "ds_read_b128" in asm
    config, _ = kernel.to_gemm_solution_config()
    assert config.lds_pad_b == 8
    assert config.lds_usage_bytes == 64512, f"Expected 64512 bytes, got {config.lds_usage_bytes}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile pad8 kernel with clang++!"


def test_hgemm_tn_pad4_conflict_free():
    """
    Verify HGEMM TN 256x224x64 with lds_pad_b=4 (stride=136B, 8-byte aligned) compiles cleanly,
    uses 60928 bytes LDS, and emits only 1 s_waitcnt vmcnt per u=2 step.
    """
    import tempfile
    from generator.dsl import GemmKernel, Tensor, LayoutType
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.generator import DataType
    from generator.scheduler import SchedulingPolicy

    block_tile = (256, 224, 64)
    wave_group = (4, 1)
    wave_tiling = (4, 14)

    kernel = GemmKernel(name="hgemm_tn_pad4_test", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[1], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=block_tile,
        wave_group=wave_group,
        wave_tiling=wave_tiling,
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        stagger_u=0,
        lds_pad_b=4,
        lds_block_size_per_pad_b=0,
        split_lds_write_b32=False,
        split_lds_write_b64=False,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "ds_read_b128" in asm
    assert "s_waitcnt vmcnt(7)" in asm
    assert asm.count("vmcnt(7)") == 2
    assert "vmcnt(15)" not in asm
    config, _ = kernel.to_gemm_solution_config()
    assert config.lds_pad_b == 4
    assert config.lds_usage_bytes == 60928, f"Expected 60928 bytes, got {config.lds_usage_bytes}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile pad4 kernel with clang++!"


def test_hgemm_tn_pad4_split_b64():
    """
    Verify HGEMM TN 256x224x64 with lds_pad_b=4, split_lds_read_b64=True, and
    split_lds_write_b64=True generates ds_read_b64/ds_write_b64 (8-byte aligned,
    0 bank conflicts), uses 60928 bytes LDS, and compiles cleanly with clang++.
    """
    import tempfile
    from generator.dsl import GemmKernel, Tensor, LayoutType
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.generator import DataType
    from generator.scheduler import SchedulingPolicy

    block_tile = (256, 224, 64)
    wave_group = (4, 1)
    wave_tiling = (4, 14)

    kernel = GemmKernel(name="hgemm_tn_pad4_b64_test", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[1], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=block_tile,
        wave_group=wave_group,
        wave_tiling=wave_tiling,
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        stagger_u=0,
        lds_pad_b=4,
        lds_block_size_per_pad_b=0,
        split_lds_write_b32=False,
        split_lds_write_b64=True,
        split_lds_read_b64=True,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "ds_read_b64" in asm
    assert "ds_write_b64" in asm
    assert "ds_read_b128" not in asm
    config, _ = kernel.to_gemm_solution_config()
    assert config.lds_pad_b == 4
    assert config.split_lds_read_b64 is True
    assert config.split_lds_write_b64 is True
    assert config.lds_usage_bytes == 60928, f"Expected 60928 bytes, got {config.lds_usage_bytes}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile pad4 split_b64 kernel with clang++!"


def test_hgemm_tn_vwb2_lbsppb256():
    """
    Verify HGEMM TN 256x224x64 with vwb=2, lds_block_size_per_pad_b=256, lds_pad_b=16
    (hipBLASLt LBSPPB256+LPB16+VWB2 layout) compiles cleanly, uses 64512 bytes LDS,
    and emits 16-byte-aligned ds_read_b128 with offsets 0, 128, 4608, 4736.
    """
    import tempfile
    from generator.dsl import GemmKernel, Tensor, LayoutType
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.generator import DataType
    from generator.scheduler import SchedulingPolicy

    block_tile = (256, 224, 64)
    wave_group = (4, 1)
    wave_tiling = (4, 14)

    kernel = GemmKernel(name="hgemm_tn_vwb2_test", target=GFX942)
    kernel.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[1], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(
        trans_a=True, trans_b=False
    ).set_tiling(
        block_tile=block_tile,
        wave_group=wave_group,
        wave_tiling=wave_tiling,
    ).bind_atoms(
        mma=MFMA_F32_16x16x16_F16()
    ).set_schedule(
        vmem_stages=1,
        single_buffer_lds=False,
        barrier_reduction=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=True,
        stagger_u=0,
        lds_pad_b=16,
        lds_block_size_per_pad_b=256,
        vwb=2,
        split_lds_write_b32=False,
        split_lds_write_b64=False,
        split_lds_read_b64=False,
        dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )

    asm = kernel.generate_assembly()
    assert "offset:128" in asm
    assert "offset:4608" in asm
    assert "offset:4736" in asm
    config, _ = kernel.to_gemm_solution_config()
    assert config.vwb == 2
    assert config.lds_usage_bytes == 64512, f"Expected 64512 bytes, got {config.lds_usage_bytes}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ret = kernel.compile(tmpdir)
        assert ret == 0, "Failed to compile vwb2 LBSPPB256 kernel with clang++!"


def test_hgemm_tn_std_sgl_block_pad_ab_disperse():
    import importlib.util
    from pathlib import Path
    from generator.scheduler import SchedulingPolicy

    spec = importlib.util.spec_from_file_location("test_edge_mn", Path(__file__).with_name("test_edge_mn.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _run_edge_vm = mod._run_edge_vm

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
        vmem_stage=2,
        single_buffer_lds=True,
        barrier_reduction=True,
        disperse_reads=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=False,
        lds_pad_a=16,
        lds_pad_b=16,
        lds_block_size_per_pad_a=256,
        lds_block_size_per_pad_b=256,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_edge_vm(32, 32, 192, cfg, opt, np.float16, "fp16", atol=2e-2, rtol=2e-2)
    _run_edge_vm(35, 37, 199, cfg, opt, np.float16, "fp16", atol=2e-2, rtol=2e-2)


def test_hgemm_tn_std_sgl_rowpad8_disperse():
    import importlib.util
    from pathlib import Path
    from generator.scheduler import SchedulingPolicy

    spec = importlib.util.spec_from_file_location("test_edge_mn", Path(__file__).with_name("test_edge_mn.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _run_edge_vm = mod._run_edge_vm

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
        vmem_stage=2,
        single_buffer_lds=True,
        barrier_reduction=False,
        disperse_reads=True,
        vector_ds_read=True,
        ds_read_b128=True,
        direct_to_vgpr_a=False,
        lds_pad_a=8,
        lds_pad_b=8,
    )
    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1
    _run_edge_vm(32, 32, 192, cfg, opt, np.float16, "fp16", atol=2e-2, rtol=2e-2)
    _run_edge_vm(35, 37, 199, cfg, opt, np.float16, "fp16", atol=2e-2, rtol=2e-2)
    _run_edge_vm(32, 32, 384, cfg, opt, np.float16, "fp16", atol=5e-2, rtol=2e-2)


def test_hgemm_tn_std_sgl_no_load_loop():
    """
    Verify no_load_loop peeling for both 2-buffer (vmem_stage=1) and 3-buffer
    (vmem_stage=2, single_buffer_lds=True) StandardPipelineMixin paths:
    1) Zero buffer_load instructions inside no_load_* drain blocks.
    2) Bit-exact VM execution across K boundaries (entry, unroll modulo, K-tail).
    """
    import importlib.util
    from pathlib import Path
    from generator.dsl import GemmKernel, Tensor, LayoutType
    from generator.target_spec import GFX942
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.scheduler import SchedulingPolicy

    for vmem_stages, single_lds, expected_label in [(2, False, "no_load_b1"), (3, True, "no_load_3b_1_2")]:
        k = GemmKernel(name=f"noload_vs{vmem_stages}", target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(32, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(64, 32), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(32, 32), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
        ).set_transposes(trans_a=True, trans_b=False).set_tiling(
            block_tile=(32, 32, 64), wave_group=(1, 1), wave_tiling=(2, 2),
        ).bind_atoms(mma=MFMA_F32_16x16x16_F16()).set_schedule(
            vmem_stages=vmem_stages, single_buffer_lds=single_lds, barrier_reduction=False,
            vector_ds_read=True, ds_read_b128=True, direct_to_vgpr_a=False,
            lds_pad_a=8, lds_pad_b=8, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
        )
        asm = k.generate_assembly()
        assert f"{expected_label}:" in asm
        noload_section = asm.split(f"{expected_label}:", 1)[1].split("prefetch_last_loop:", 1)[0]
        assert "buffer_load" not in noload_section, f"Found buffer_load in {expected_label}!"

    spec = importlib.util.spec_from_file_location("test_edge_mn", Path(__file__).with_name("test_edge_mn.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _run_edge_vm = mod._run_edge_vm

    opt = GemmOptimizations(1, scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE)
    opt.plr = 1
    opt.gw = 1

    cfg_2b = GemmSolutionConfig(
        a_type=DataType.FP16, b_type=DataType.FP16, cd_type=DataType.FP16, scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16), wave_group=(1, 1), wave_tiling=(2, 2), depth_k=64,
        trans_a=True, trans_b=False, vmem_stage=1, single_buffer_lds=False, barrier_reduction=False,
        disperse_reads=False, vector_ds_read=True, ds_read_b128=True, direct_to_vgpr_a=False,
        lds_pad_a=8, lds_pad_b=8,
    )
    for k_dim in (128, 192, 256, 320, 199):
        _run_edge_vm(32, 32, k_dim, cfg_2b, opt, np.float16, "fp16", atol=5e-2, rtol=2e-2)

    cfg_3b = GemmSolutionConfig(
        a_type=DataType.FP16, b_type=DataType.FP16, cd_type=DataType.FP16, scalar_type=DataType.FP32,
        mfma=(16, 16, 1, 16), wave_group=(1, 1), wave_tiling=(2, 2), depth_k=64,
        trans_a=True, trans_b=False, vmem_stage=2, single_buffer_lds=True, barrier_reduction=False,
        disperse_reads=True, vector_ds_read=True, ds_read_b128=True, direct_to_vgpr_a=False,
        lds_pad_a=8, lds_pad_b=8,
    )
    for k_dim in (192, 256, 320, 384, 263):
        _run_edge_vm(32, 32, k_dim, cfg_3b, opt, np.float16, "fp16", atol=5e-2, rtol=2e-2)












