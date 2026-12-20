"""Wave32 ISA tests, including an optional native .co launch on gfx1201."""

import os
import struct

import numpy as np
import pytest

from generator.generator import compile_bundle, generate_bundle_assembly, generate_kernel_assembly
from generator.isa import (
    DEFAULT_CLANG_PATH,
    FunctionArgument,
    FunctionMeta,
    GpuContext,
    SgprRange,
    Vgpr,
    VgprRange,
)
from generator.target_spec import GFX1201
from vm.gcn_virtual_machine import GcnVirtualMachine


FORMATS = ("bf16", "f16", "fp8_fp8")
VM_ADDRESSES = (0, 4096, 8192, 12288)


def tile_kernel(fmt):
    ctx = GpuContext(GFX1201)
    fp8 = fmt == "fp8_fp8"
    width = 2 if fp8 else 4
    a = VgprRange(4, width)
    b = VgprRange(8, width)
    c = VgprRange(12, 8)
    d = VgprRange(20, 8)
    a_base, b_base, c_base, d_base = (SgprRange(i, 2) for i in (4, 6, 8, 10))
    ctx.s_load_b128(SgprRange(4, 4), SgprRange(0, 2))
    ctx.s_load_b128(SgprRange(8, 4), SgprRange(0, 2), 16)
    ctx.v_lshlrev_b32(Vgpr(1), 3 if fp8 else 4, Vgpr(0))
    ctx.v_lshlrev_b32(Vgpr(2), 5, Vgpr(0))
    ctx.s_wait_kmcnt(0)
    load = ctx.global_load_b64 if fp8 else ctx.global_load_b128
    load(a, Vgpr(1), sbase=a_base)
    load(b, Vgpr(1), sbase=b_base)
    ctx.global_load_b128(VgprRange(12, 4), Vgpr(2), sbase=c_base)
    ctx.global_load_b64(VgprRange(16, 2), Vgpr(2), 16, c_base)
    for slot in (6, 7):
        ctx.global_load_b32(Vgpr(12 + slot), Vgpr(2), slot * 4, c_base)
    ctx.s_wait_samplecnt(0)
    ctx.s_wait_loadcnt(0)

    # Stage A through LDS. Clobber the original registers before the reload.
    if fp8:
        ctx.ds_store_b64(Vgpr(1), a)
    else:
        ctx.ds_store_b128(Vgpr(1), a)
    ctx.ds_store_b32(Vgpr(1), Vgpr(0), 512)
    ctx.s_wait_dscnt(0)
    ctx.s_barrier_signal()
    ctx.s_barrier_wait()
    for register in a.split():
        ctx.v_mov_b32(register, 0)
    if fp8:
        ctx.ds_load_b64(a, Vgpr(1))
    else:
        ctx.ds_load_b128(a, Vgpr(1))
    ctx.ds_load_b32(Vgpr(3), Vgpr(1), 512)
    ctx.s_wait_dscnt(0)

    getattr(ctx, f"v_wmma_f32_16x16x16_{fmt}")(d, a, b, c)
    ctx.global_store_b128(Vgpr(2), VgprRange(20, 4), sbase=d_base)
    ctx.global_store_b64(Vgpr(2), VgprRange(24, 2), 16, d_base)
    for slot in (6, 7):
        ctx.global_store_b32(Vgpr(2), Vgpr(20 + slot), slot * 4, d_base)
    # Store the LDS lane IDs after D to verify the b32 store/load as well.
    ctx.global_store_b32(Vgpr(2), Vgpr(3), 1024, d_base)
    ctx.s_wait_storecnt(0)
    ctx.s_endpgm()

    args = [FunctionArgument("global_buffer", name, None, 8) for name in ("a", "b", "c", "d")]
    meta = FunctionMeta(f"wmma_{fmt}", args, GFX1201)
    meta.group_segment_fixed_size = 1024
    meta.workgroup_size = 32
    return ctx, meta


def tile_data(fmt, case):
    rng = np.random.default_rng(183)
    if fmt == "fp8_fp8":
        # Include negative zero, then exercise exponent 15 and subnormals separately.
        values = np.array([0, 1, -1, 0.5, -2, 3, -4, 8, -0.0], dtype=np.float32)
        codes = np.array([0, 0x38, 0xB8, 0x30, 0xC0, 0x44, 0xC8, 0x50, 0x80], dtype=np.uint8)
        if case == "permutation":
            values = np.append(values, np.float32([448, -2**-9, 2**-9]))
            codes = np.append(codes, np.uint8([0x7E, 0x81, 0x01]))
    else:
        values = np.arange(-31, 32, dtype=np.float32) / 16
        codes = ((values.view(np.uint32) >> 16).astype("<u2") if fmt == "bf16"
                 else values.astype("<f2").view("<u2"))

    b = rng.integers(len(values), size=(16, 16))
    a = rng.integers(len(values), size=(16, 16))
    if case == "permutation":
        a.fill(np.flatnonzero(values == 0)[0])
        for row, k in enumerate(rng.permutation(16)):
            a[row, k] = np.flatnonzero(values == (1 if row % 2 else -1))[0]
    c = rng.integers(-64, 64, size=(16, 16)).astype(np.float32) / 16

    even_k = [0, 1, 2, 3, 8, 9, 10, 11]
    odd_k = [4, 5, 6, 7, 12, 13, 14, 15]

    def input_lanes(encoded_rows):
        return np.ascontiguousarray(
            np.concatenate((encoded_rows[:, even_k], encoded_rows[:, odd_k]))
        )

    def accumulator_lanes(matrix):
        return np.ascontiguousarray(matrix.reshape(2, 8, 16).transpose(0, 2, 1)).reshape(32, 8)

    reference = accumulator_lanes(values[a] @ values[b] + c)
    return input_lanes(codes[a]), input_lanes(codes[b].T), accumulator_lanes(c), reference


def run_vm(fmt, a, b, c):
    ctx, _ = tile_kernel(fmt)
    vm = GcnVirtualMachine(32, 32, wavefront_size=32, target=GFX1201)
    vm.v[0] = list(range(32))
    struct.pack_into("<4Q", vm.smem.mem, 0, *VM_ADDRESSES)
    for offset, data in zip(VM_ADDRESSES, (a, b, c)):
        vm.vmem.mem[offset:offset + data.nbytes] = data.tobytes()
    vm.run(ctx)
    result = np.frombuffer(vm.vmem.mem, dtype="<f4", count=256, offset=VM_ADDRESSES[3])
    lane_ids = np.frombuffer(vm.vmem.mem, dtype="<u4", count=256,
                             offset=VM_ADDRESSES[3] + 1024)[::8]
    np.testing.assert_array_equal(lane_ids, np.arange(32))
    return result.reshape(32, 8)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("case", ("dense", "permutation"))
def test_wave32_wmma_vm(fmt, case):
    a, b, c, expected = tile_data(fmt, case)
    np.testing.assert_array_equal(run_vm(fmt, a, b, c), expected)


def test_gfx12_wait_counters():
    ctx = GpuContext()
    addr = VgprRange(0, 2)
    value, first, second = Vgpr(2), Vgpr(3), Vgpr(4)
    ctx.v_mov_b32(value, 42)
    ctx.ds_store_b32(Vgpr(0), value)
    ctx.global_store_b32(addr, value, 32)
    ctx.global_load_b32(first, addr)
    ctx.global_load_b32(second, addr, 4)
    ctx.s_wait_loadcnt(1)
    ctx.s_wait_dscnt(3)
    vm = GcnVirtualMachine(16, 8, wavefront_size=32)
    vm.v[0] = list(range(0, 32 * 64, 64))
    for address in vm.v[0]:
        struct.pack_into("<II", vm.vmem.mem, address, 10, 20)

    vm.run(ctx)
    assert vm.v[first.index] == [10] * 32
    assert vm.v[second.index] == [0] * 32
    assert vm.vmem.mem[32:36] == bytes(4)
    assert vm.lds.mem[0:4] == bytes(4)
    vm.s_wait_storecnt(0)
    assert struct.unpack_from("<I", vm.vmem.mem, 32) == (42,)
    assert vm.v[second.index] == [0] * 32
    vm.s_wait_dscnt(0)
    assert struct.unpack_from("<I", vm.lds.mem) == (42,)
    vm.s_wait_loadcnt(0)
    assert vm.v[second.index] == [20] * 32


def test_gfx12_metadata():
    ctx, meta = tile_kernel("bf16")
    asm = generate_kernel_assembly(ctx, meta)
    assert '.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"' in asm
    assert ".amdhsa_wavefront_size32 1" in asm
    assert ".amdhsa_accum_offset" not in asm
    assert ".agpr_count" not in asm
    assert ".amdhsa_next_free_vgpr 28" in asm
    assert ".amdhsa_next_free_sgpr 12" in asm
    assert ".wavefront_size: 32" in asm
    assert ".kernarg_segment_size: 32" in asm
    with pytest.raises(ValueError, match="VGPR ranges"):
        ctx.v_wmma_f32_16x16x16_bf16(*(VgprRange(i, 8) for i in (0, 8, 16, 24)))


@pytest.fixture(scope="module")
def gfx12_code_object(tmp_path_factory):
    if not os.path.isfile(DEFAULT_CLANG_PATH):
        pytest.skip("ROCm assembler is unavailable")
    parts = [generate_kernel_assembly(*tile_kernel(fmt), generate_parts=True) for fmt in FORMATS]
    asm = generate_bundle_assembly("gfx1201", parts)
    folder = tmp_path_factory.mktemp("gfx12")
    assert compile_bundle("wmma", asm, "gfx1201", str(folder), {}) == 0
    return folder / "wmma.co"


def test_gfx12_assembler(gfx12_code_object):
    assert gfx12_code_object.read_bytes().startswith(b"\x7fELF")


@pytest.fixture(scope="module")
def gfx1201_device():
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("ROCm GPU is unavailable")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    return torch


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("case", ("dense", "permutation"))
def test_wave32_wmma_hardware(gfx1201_device, gfx12_code_object, fmt, case):
    from pytorch_ext.hip_driver import get_kernel_function, launch_kernel

    torch = gfx1201_device
    a, b, c, expected = tile_data(fmt, case)
    inputs = [torch.from_numpy(data.view(np.uint8)).cuda() for data in (a, b, c)]
    output = torch.zeros(2048, dtype=torch.uint8, device="cuda")
    fn = get_kernel_function(str(gfx12_code_object), f"wmma_{fmt}")
    args = struct.pack("<4Q", *(tensor.data_ptr() for tensor in (*inputs, output)))
    launch_kernel(fn, (1, 1, 1), (32, 1, 1), args,
                  stream_ptr=torch.cuda.current_stream().cuda_stream)
    raw = output.cpu().numpy()
    result = raw[:1024].view("<f4").reshape(32, 8)
    np.testing.assert_array_equal(raw[1024:].view("<u4")[::8], np.arange(32))
    np.testing.assert_array_equal(result, run_vm(fmt, a, b, c))
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("fmt,scale,out_dtype,m", (
    ("bf16", "none", "fp32", 64), ("fp8", "tensor", "fp32", 64),
    ("fp8", "row", "fp32", 64), ("fp8", "tensor", "bf16", 64),
    ("fp8", "row", "bf16", 64), ("fp8", "a_row", "bf16", 64),
    ("fp8", "b_channel", "bf16", 64), ("fp8", "row", "bf16", 65),
    ("fp8", "row", "fp32", 71), ("fp8", "a_row", "bf16", 1),
))
def test_gfx12_gemm_vm(fmt, scale, out_dtype, m):
    from dataclasses import replace
    from generator.gfx12_gemm import Gfx12Gemm

    n, k = 64, 128 if fmt == "fp8" else 32
    kernel = Gfx12Gemm(m, n, k, fmt, scale, out_dtype)
    if kernel.runtime_m:
        assert kernel.assembly() is replace(kernel, m=128).assembly()
    context, _ = kernel.emit()
    rng = np.random.default_rng(10)
    indices_a = rng.integers(0, 5, size=(m, k))
    indices_b = rng.integers(0, 5, size=(n, k))
    domain = np.array([0, 1, -1, 0.5, -2], dtype=np.float32)
    enc = np.array([0, 0x38, 0xB8, 0x30, 0xC0], dtype=np.uint8)
    if fmt == "bf16":
        enc = (domain.view(np.uint32) >> 16).astype("<u2")
    a, b = enc[indices_a], enc[indices_b]
    a_scale = np.arange(1, m + 1, dtype=np.float32) / m if kernel.row_scale else np.array([0.5], dtype="f")
    b_scale = np.arange(1, n + 1, dtype=np.float32) / n if kernel.channel_scale else np.array([0.25], dtype="f")
    ref = domain[indices_a] @ domain[indices_b].T
    if scale != "none":
        ref = ref * a_scale[:, None] * b_scale[None, :]

    waves = [GcnVirtualMachine(32, 256, wavefront_size=32, target=GFX1201) for _ in range(4)]
    vm = waves[0]
    # Each scenario can place either A or its scales flush against the end
    # of global memory, leaving invalid vector reads with no backing bytes.
    a_addr = 65536 - a.nbytes if m == 65 else 0
    scale_addr = 65536 - a_scale.nbytes if m in (1, 71) else 45056
    for addr, data in ((a_addr, a), (12288, b), (scale_addr, a_scale), (46080, b_scale)):
        vm.vmem.mem[addr:addr + data.nbytes] = data.tobytes()
    end = 23040 + ref.size * (2 if out_dtype == "bf16" else 4)
    vm.vmem.mem[end:end + 128] = b"\xa5" * 128
    for wave_index, wave in enumerate(waves):
        struct.pack_into("<5QII", wave.smem.mem, 0, a_addr, 12288, 23040,
                         scale_addr, 46080, m if kernel.runtime_m else 0, 0)
        wave.v[0] = list(range(wave_index * 32, (wave_index + 1) * 32))
    for x in range(kernel.grid[0]):
        for y in range(kernel.grid[1]):
            for wave in waves:
                wave.workgroup_id = (x, y)
            GcnVirtualMachine.run_workgroup(context, waves)
    if out_dtype == "bf16":
        bits = ref.view(np.uint32)
        ref = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    output = np.frombuffer(vm.vmem.mem, dtype=ref.dtype, count=m*n, offset=23040).reshape(m, n)
    np.testing.assert_array_equal(output, ref)
    assert vm.vmem.mem[end:end + 128] == b"\xa5" * 128


@pytest.mark.parametrize("fmt,mode,m,n,k", (
    ("bf16", "none", 64, 128, 64), ("bf16", "none", 16, 256, 64),
    ("bf16", "none", 256, 192, 96), ("bf16", "none", 1024, 256, 96),
    ("bf16", "none", 1024, 192, 192),
    ("bf16", "none", 512, 4608, 3584), ("bf16", "none", 2048, 4608, 3584),
    ("fp8", "tensor", 64, 128, 64), ("fp8", "row", 65, 128, 64),
    ("fp8", "row", 513, 384, 256),
))
def test_gfx12_gemm_hardware(gfx1201_device, fmt, mode, m, n, k):
    from pytorch_ext.gfx12_asm import asm_gemm

    torch = gfx1201_device
    dtype = torch.bfloat16 if fmt == "bf16" else torch.float8_e4m3fn
    a = (torch.randint(-8, 9, (m, k), device="cuda") / 4).to(dtype)
    b = (torch.randint(-8, 9, (n, k), device="cuda") / 4).to(dtype)
    expected = a.float() @ b.float().T
    kwargs = {}
    if mode != "none":
        sa = torch.linspace(.25, 1, m if mode == "row" else 1, device="cuda")
        sb = torch.linspace(.25, 1, n if mode == "row" else 1, device="cuda")
        kwargs = dict(scale_a=sa, scale_b=sb)
        expected = expected * sa[:, None] * sb
    torch.testing.assert_close(asm_gemm(a, b, **kwargs), expected)
