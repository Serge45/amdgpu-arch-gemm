from __future__ import annotations

import math
import struct
import tempfile
import numpy as np
import pytest

from generator.config import DataType
from generator.flash_attention import (
    FlashAttentionConfig,
    compile_fa2_kernel,
    default_fa2_arguments,
    flash_attention_fwd,
)
from generator.isa import GpuContext
from vm.gcn_virtual_machine import GcnVirtualMachine


def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32 + 0x7FFF + lsb
    return (rounded >> 16).astype(np.uint16)


def _bf16_u16_to_fp32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _run_fa2_vm(
    seq_q: int,
    seq_kv: int,
    head_dim: int,
    dtype: DataType,
    causal: bool,
    block_c: int = 16,
    atol: float = 2e-2,
    q_tiles_per_wave: int = 1,
    window_size: int = 0,
    causal_offset: int = 0,
    softcap: float = 0.0,
) -> None:
    np.random.seed(42)
    q_f32 = np.random.uniform(-0.8, 0.8, size=(seq_q, head_dim)).astype(np.float32)
    k_f32 = np.random.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)
    v_f32 = np.random.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)

    if dtype == DataType.FP16:
        q_raw = q_f32.astype(np.float16)
        k_raw = k_f32.astype(np.float16)
        v_raw = v_f32.astype(np.float16)
        q_ref = q_raw.astype(np.float32)
        k_ref = k_raw.astype(np.float32)
        v_ref = v_raw.astype(np.float32)
        q_bytes, k_bytes, v_bytes = q_raw.tobytes(), k_raw.tobytes(), v_raw.tobytes()
    elif dtype == DataType.BF16:
        q_u16 = _fp32_to_bf16_u16(q_f32)
        k_u16 = _fp32_to_bf16_u16(k_f32)
        v_u16 = _fp32_to_bf16_u16(v_f32)
        q_ref = _bf16_u16_to_fp32(q_u16)
        k_ref = _bf16_u16_to_fp32(k_u16)
        v_ref = _bf16_u16_to_fp32(v_u16)
        q_bytes, k_bytes, v_bytes = q_u16.tobytes(), k_u16.tobytes(), v_u16.tobytes()
    else:
        q_u8 = np.array([GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in q_f32.ravel()], dtype=np.uint8)
        k_u8 = np.array([GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in k_f32.ravel()], dtype=np.uint8)
        v_u8 = np.array([GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in v_f32.ravel()], dtype=np.uint8)
        q_ref = np.array([GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in q_u8], dtype=np.float32).reshape(q_f32.shape)
        k_ref = np.array([GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in k_u8], dtype=np.float32).reshape(k_f32.shape)
        v_ref = np.array([GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in v_u8], dtype=np.float32).reshape(v_f32.shape)
        q_bytes, k_bytes, v_bytes = q_u8.tobytes(), k_u8.tobytes(), v_u8.tobytes()

    scale = 1.0 / math.sqrt(head_dim)
    scores = (q_ref @ k_ref.T) * scale
    if softcap > 0.0:
        scores = np.tanh(scores / softcap) * softcap
    q_idx = np.arange(seq_q)[:, None] + causal_offset
    k_idx = np.arange(seq_kv)[None, :]
    if causal:
        scores = np.where(k_idx > q_idx, -1e30, scores)
    if window_size > 0:
        scores = np.where(k_idx + window_size <= q_idx, -1e30, scores)
    scores_max = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - scores_max)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ref_o = probs @ v_ref

    q_off = 0
    k_off = len(q_bytes)
    v_off = k_off + len(k_bytes)
    o_off = v_off + len(v_bytes)
    o_size = seq_q * head_dim * 2

    vm = GcnVirtualMachine(104, 256, 64)
    context = GpuContext()
    cfg = FlashAttentionConfig(
        head_dim=head_dim,
        block_r=16 * q_tiles_per_wave,
        block_c=block_c,
        dtype=dtype,
        q_tiles_per_wave=q_tiles_per_wave,
    )

    for i in range(64):
        vm.v[0][i] = i
    vm.s[0] = 0
    vm.s[1] = 0
    vm.s[2] = 0
    vm.s[3] = 0
    vm.s[4] = 0

    scale_log2e = scale * math.log2(math.e)
    vm.smem.mem[0:8] = int.to_bytes(q_off, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(k_off, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(v_off, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(o_off, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(seq_q, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(seq_kv, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(1, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(1, 4, "little")
    vm.smem.mem[48:52] = struct.pack("f", scale_log2e)
    vm.smem.mem[52:56] = int.to_bytes(1 if causal else 0, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(window_size, 4, "little")
    vm.smem.mem[60:64] = int.to_bytes(causal_offset, 4, "little")
    if softcap > 0.0:
        vm.smem.mem[64:68] = struct.pack("f", softcap * math.log2(math.e))
        vm.smem.mem[68:72] = struct.pack("f", 2.0 / softcap)

    vm.vmem.mem[q_off:k_off] = bytearray(q_bytes)
    vm.vmem.mem[k_off:v_off] = bytearray(k_bytes)
    vm.vmem.mem[v_off:o_off] = bytearray(v_bytes)

    flash_attention_fwd(context, "fa2_vm_test", "gfx942", cfg, default_fa2_arguments())
    vm.run(context)

    raw_o = vm.vmem.mem[o_off : o_off + o_size]
    if dtype in (DataType.FP16, DataType.FP8):
        out_o = np.frombuffer(raw_o, dtype=np.float16).reshape((seq_q, head_dim)).astype(np.float32)
    else:
        out_u16 = np.frombuffer(raw_o, dtype=np.uint16).reshape((seq_q, head_dim))
        out_o = _bf16_u16_to_fp32(out_u16)

    max_diff = float(np.max(np.abs(out_o - ref_o)))
    assert np.allclose(out_o, ref_o, atol=atol, rtol=2e-2), f"FA2 VM mismatch! max_diff={max_diff}"


@pytest.mark.parametrize(
    "seq_q,seq_kv,head_dim,dtype,causal,atol",
    [
        (16, 32, 64, DataType.FP16, False, 2e-2),
        (16, 32, 64, DataType.FP16, True, 2e-2),
        (16, 32, 128, DataType.FP16, True, 2e-2),
        (13, 27, 64, DataType.FP16, False, 2e-2),
        (13, 27, 64, DataType.FP16, True, 2e-2),
        (16, 32, 64, DataType.BF16, True, 5e-2),
    ],
)
def test_flash_attention_vm(seq_q, seq_kv, head_dim, dtype, causal, atol):
    _run_fa2_vm(seq_q, seq_kv, head_dim, dtype, causal, block_c=16, atol=atol)


@pytest.mark.parametrize(
    "seq_q,seq_kv,head_dim,causal",
    [
        (16, 32, 64, False),
        (16, 32, 64, True),
        (13, 37, 128, True),
    ],
)
def test_flash_attention_fp8_vm(seq_q, seq_kv, head_dim, causal):
    _run_fa2_vm(seq_q, seq_kv, head_dim, DataType.FP8, causal, block_c=32, atol=5e-2)


@pytest.mark.parametrize("dtype", [DataType.FP16, DataType.BF16, DataType.FP8])
def test_flash_attention_compile_mi300x(dtype):
    from generator.flash_attention import generate_fa2_assembly
    cfg = FlashAttentionConfig(head_dim=128, block_r=64, block_c=64, dtype=dtype, arch="gfx942")
    _, meta = generate_fa2_assembly(f"fa2_fwd_d128_{dtype.name.lower()}", cfg)
    accum_off = max((meta.vgpr_count + 3) // 4 * 4, 4)
    assert accum_off + meta.agpr_count <= 128
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = compile_fa2_kernel(f"fa2_fwd_d128_{dtype.name.lower()}", cfg, tmpdir)
        assert ret == 0


@pytest.mark.parametrize(
    "block_r,block_c,dtype",
    [
        (128, 64, DataType.BF16),
        (128, 64, DataType.FP8),
    ],
)
def test_flash_attention_large_tile_compile_mi300x(block_r, block_c, dtype):
    from generator.flash_attention import generate_fa2_assembly
    cfg = FlashAttentionConfig(
        head_dim=128, block_r=block_r, block_c=block_c, dtype=dtype, arch="gfx942"
    )
    _, meta = generate_fa2_assembly(
        f"fa2_fwd_d128_r{block_r}_c{block_c}_{dtype.name.lower()}", cfg
    )
    accum_off = max((meta.vgpr_count + 3) // 4 * 4, 4)
    assert accum_off + meta.agpr_count <= 128
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = compile_fa2_kernel(
            f"fa2_fwd_d128_r{block_r}_c{block_c}_{dtype.name.lower()}", cfg, tmpdir
        )
        assert ret == 0


@pytest.mark.parametrize("dtype,atol", [(DataType.BF16, 5e-2), (DataType.FP8, 5e-2)])
def test_flash_attention_q2_vm(dtype, atol):
    _run_fa2_vm(29, 37, 64, dtype, causal=True, block_c=32, atol=atol, q_tiles_per_wave=2)


def test_flash_attention_separate_lds_xor_vm():
    _run_fa2_vm(29, 77, 64, DataType.BF16, causal=True, block_c=64, atol=5e-2, q_tiles_per_wave=2)


@pytest.mark.parametrize("dtype", [DataType.FP16, DataType.BF16, DataType.FP8])
def test_flash_attention_q2_compile_mi300x(dtype):
    from generator.flash_attention import generate_fa2_assembly
    cfg = FlashAttentionConfig(
        head_dim=128,
        block_r=128,
        block_c=64,
        dtype=dtype,
        arch="gfx942",
        q_tiles_per_wave=2,
    )
    _, meta = generate_fa2_assembly(f"fa2_fwd_d128_r128_c64_q2_{dtype.name.lower()}", cfg)
    accum_off = max((meta.vgpr_count + 3) // 4 * 4, 4)
    assert accum_off + meta.agpr_count <= 256
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = compile_fa2_kernel(f"fa2_fwd_d128_r128_c64_q2_{dtype.name.lower()}", cfg, tmpdir)
        assert ret == 0


@pytest.mark.parametrize("dtype", [DataType.BF16, DataType.FP8])
def test_flash_attention_ping_pong_compile_mi300x(dtype):
    from generator.flash_attention import generate_fa2_assembly
    cfg = FlashAttentionConfig(
        head_dim=128,
        block_r=256,
        block_c=64,
        dtype=dtype,
        arch="gfx942",
        q_tiles_per_wave=2,
        ping_pong=True,
    )
    _, meta = generate_fa2_assembly(f"fa2_fwd_d128_r256_c64_q2_pp_{dtype.name.lower()}", cfg)
    accum_off = max((meta.vgpr_count + 3) // 4 * 4, 4)
    assert accum_off + meta.agpr_count <= 256
    assert cfg.lds_usage_bytes <= 65536
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = compile_fa2_kernel(f"fa2_fwd_d128_r256_c64_q2_pp_{dtype.name.lower()}", cfg, tmpdir)
        assert ret == 0


@pytest.mark.parametrize("dtype,atol", [(DataType.BF16, 3e-2), (DataType.FP8, 6e-2)])
def test_flash_attention_chunked_prefill_vm(dtype, atol):
    _run_fa2_vm(
        16,
        32,
        64,
        dtype,
        causal=True,
        block_c=32,
        atol=atol,
        q_tiles_per_wave=1,
        window_size=0,
        causal_offset=16,
    )


@pytest.mark.parametrize("dtype,atol", [(DataType.BF16, 3e-2), (DataType.FP8, 6e-2)])
@pytest.mark.parametrize("causal_offset", [0, 16])
def test_flash_attention_sliding_window_vm(dtype, atol, causal_offset):
    _run_fa2_vm(
        16,
        32,
        64,
        dtype,
        causal=True,
        block_c=32,
        atol=atol,
        q_tiles_per_wave=1,
        window_size=8,
        causal_offset=causal_offset,
    )


@pytest.mark.parametrize("dtype,atol", [(DataType.BF16, 3e-2), (DataType.FP8, 6e-2)])
def test_flash_attention_softcap_and_d256_vm(dtype, atol):
    _run_fa2_vm(
        16,
        32,
        256,
        dtype,
        causal=True,
        block_c=32,
        atol=atol,
        q_tiles_per_wave=1,
        softcap=50.0,
    )
