import math
import struct

import numpy as np
import pytest

from generator.config import DataType
from generator.flash_decoding import (
    FlashDecodingConfig,
    compile_flash_decoding_bundle,
    default_fd_paged_split_arguments,
    default_fd_reduce_arguments,
    default_fd_split_arguments,
    flash_decoding_reduce,
    flash_decoding_split_kv,
)
from generator.isa import GpuContext
from vm.gcn_virtual_machine import GcnVirtualMachine


def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    u32_rounded = u32 + 0x7FFF + lsb
    return (u32_rounded >> 16).astype(np.uint16)


def _bf16_u16_to_fp32(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.uint32) << 16).view(np.float32)


def _run_fd_vm(
    seq_kv: int,
    head_dim: int,
    num_splits: int,
    dtype: DataType,
    kv_dtype: DataType | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    softcap: float = 0.0,
) -> None:
    np.random.seed(123)
    q_f32 = np.random.uniform(-0.8, 0.8, size=(head_dim,)).astype(np.float32)
    k_f32 = np.random.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)
    v_f32 = np.random.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)

    if dtype == DataType.FP16:
        q_raw = q_f32.astype(np.float16)
        q_ref = q_raw.astype(np.float32)
        q_bytes = q_raw.tobytes()
    else:
        q_u16 = _fp32_to_bf16_u16(q_f32)
        q_ref = _bf16_u16_to_fp32(q_u16)
        q_bytes = q_u16.tobytes()

    eff_kv_dtype = kv_dtype if kv_dtype is not None else dtype
    if eff_kv_dtype == DataType.FP8:
        k_u8 = np.array(
            [GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in k_f32.ravel()],
            dtype=np.uint8,
        )
        v_u8 = np.array(
            [GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in v_f32.ravel()],
            dtype=np.uint8,
        )
        k_ref = (
            np.array(
                [GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in k_u8],
                dtype=np.float32,
            ).reshape(k_f32.shape)
            * k_scale
        )
        v_ref = (
            np.array(
                [GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in v_u8],
                dtype=np.float32,
            ).reshape(v_f32.shape)
            * v_scale
        )
        k_bytes, v_bytes = k_u8.tobytes(), v_u8.tobytes()
    elif eff_kv_dtype == DataType.FP16:
        k_raw = k_f32.astype(np.float16)
        v_raw = v_f32.astype(np.float16)
        k_ref = k_raw.astype(np.float32)
        v_ref = v_raw.astype(np.float32)
        k_bytes, v_bytes = k_raw.tobytes(), v_raw.tobytes()
    else:
        k_u16 = _fp32_to_bf16_u16(k_f32)
        v_u16 = _fp32_to_bf16_u16(v_f32)
        k_ref = _bf16_u16_to_fp32(k_u16)
        v_ref = _bf16_u16_to_fp32(v_u16)
        k_bytes, v_bytes = k_u16.tobytes(), v_u16.tobytes()

    scale = 1.0 / math.sqrt(head_dim)
    scores = (k_ref @ q_ref) * scale
    if softcap > 0.0:
        scores = np.tanh(scores / softcap) * softcap
    scores_max = np.max(scores)
    probs = np.exp(scores - scores_max)
    probs = probs / np.sum(probs)
    ref_o = probs @ v_ref

    q_off = 0
    k_off = q_off + len(q_bytes)
    v_off = k_off + len(k_bytes)
    po_off = v_off + len(v_bytes)
    po_size = num_splits * head_dim * 4
    pm_off = po_off + po_size
    pm_size = num_splits * 4
    pl_off = pm_off + pm_size
    pl_size = num_splits * 4
    o_off = pl_off + pl_size
    o_size = head_dim * 2

    vmem_bytes = bytearray(o_off + o_size)
    vmem_bytes[q_off:k_off] = q_bytes
    vmem_bytes[k_off:v_off] = k_bytes
    vmem_bytes[v_off:po_off] = v_bytes

    cfg = FlashDecodingConfig(
        head_dim=head_dim, num_waves=1, dtype=dtype, kv_dtype=eff_kv_dtype
    )
    scale_log2e = scale * math.log2(math.e) * (k_scale if eff_kv_dtype == DataType.FP8 else 1.0)

    # Pass 1 across each split_id
    for split_id in range(num_splits):
        vm = GcnVirtualMachine(104, 128, 64)
        for i in range(64):
            vm.v[0][i] = i
        vm.s[0] = 0
        vm.s[1] = 0
        vm.s[2] = split_id
        vm.s[3] = 0
        vm.s[4] = 0
        kernargs = struct.pack(
            "<QQQQQQIIIIff",
            q_off,
            k_off,
            v_off,
            po_off,
            pm_off,
            pl_off,
            seq_kv,
            1,
            1,
            num_splits,
            scale_log2e,
            v_scale if eff_kv_dtype == DataType.FP8 else 1.0,
        )
        vm.smem.mem[0 : len(kernargs)] = kernargs
        vm.smem.mem[72:76] = struct.pack("f", softcap * math.log2(math.e) if softcap > 0.0 else 0.0)
        vm.smem.mem[76:80] = struct.pack("f", 2.0 / softcap if softcap > 0.0 else 0.0)
        vm.vmem.mem = vmem_bytes

        ctx = GpuContext()
        flash_decoding_split_kv(
            ctx, "fd_split_kv_vm", "gfx942", cfg, default_fd_split_arguments()
        )
        vm.run(ctx)
        vmem_bytes = vm.vmem.mem

    # Pass 2 (reduce)
    vm2 = GcnVirtualMachine(104, 128, 64)
    for i in range(64):
        vm2.v[0][i] = i
    vm2.s[0] = 0
    vm2.s[1] = 0
    vm2.s[2] = 0
    vm2.s[3] = 0
    vm2.s[4] = 0
    kernargs2 = struct.pack(
        "<QQQQIIII",
        po_off,
        pm_off,
        pl_off,
        o_off,
        1,
        num_splits,
        head_dim,
        0,
    )
    vm2.smem.mem[0 : len(kernargs2)] = kernargs2
    vm2.vmem.mem = vmem_bytes

    ctx2 = GpuContext()
    flash_decoding_reduce(
        ctx2, "fd_reduce_vm", "gfx942", cfg, default_fd_reduce_arguments()
    )
    vm2.run(ctx2)

    raw_o = bytes(vm2.vmem.mem[o_off : o_off + o_size])
    if dtype == DataType.FP16:
        vm_o = np.frombuffer(raw_o, dtype=np.float16).astype(np.float32)
        atol, rtol = 5e-3, 5e-3
    else:
        vm_o = _bf16_u16_to_fp32(np.frombuffer(raw_o, dtype=np.uint16))
        atol, rtol = 2e-2, 2e-2

    np.testing.assert_allclose(vm_o, ref_o, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "seq_kv,head_dim,num_splits,dtype",
    [
        (32, 64, 2, DataType.FP16),
        (27, 128, 3, DataType.FP16),
        (32, 64, 2, DataType.BF16),
        (32, 128, 2, DataType.BF16),
    ],
)
def test_flash_decoding_vm(
    seq_kv: int, head_dim: int, num_splits: int, dtype: DataType
) -> None:
    _run_fd_vm(seq_kv, head_dim, num_splits, dtype)


@pytest.mark.parametrize("dtype", [DataType.FP16, DataType.BF16])
def test_flash_decoding_compile_co(tmp_path, dtype: DataType) -> None:
    cfg = FlashDecodingConfig(head_dim=128, num_waves=4, dtype=dtype)
    co_path = compile_flash_decoding_bundle(str(tmp_path), cfg, prefix=f"fd_{dtype.name}")
    with open(co_path, "rb") as f:
        assert f.read(4) == b"\x7fELF"


@pytest.mark.parametrize(
    "seq_kv,head_dim,num_splits,dtype",
    [
        (32, 64, 2, DataType.FP16),
        (73, 128, 2, DataType.BF16),
    ],
)
def test_flash_decoding_fp8_kv_vm(
    seq_kv: int, head_dim: int, num_splits: int, dtype: DataType
) -> None:
    _run_fd_vm(
        seq_kv,
        head_dim,
        num_splits,
        dtype,
        kv_dtype=DataType.FP8,
        k_scale=0.25,
        v_scale=0.5,
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [DataType.FP16, DataType.BF16])
def test_flash_decoding_fp8_kv_compile_co(tmp_path, head_dim: int, dtype: DataType) -> None:
    cfg = FlashDecodingConfig(
        head_dim=head_dim, num_waves=4, dtype=dtype, kv_dtype=DataType.FP8
    )
    co_path = compile_flash_decoding_bundle(
        str(tmp_path), cfg, prefix=f"fd_{dtype.name}_kvfp8_d{head_dim}"
    )
    with open(co_path, "rb") as f:
        assert f.read(4) == b"\x7fELF"


@pytest.mark.parametrize(
    "seq_kv,head_dim,num_splits,dtype,kv_dtype",
    [
        (53, 128, 2, DataType.BF16, DataType.BF16),
        (73, 64, 2, DataType.FP16, DataType.FP8),
        (73, 128, 2, DataType.BF16, DataType.FP8),
    ],
)
def test_flash_decoding_paged_vm(
    seq_kv: int, head_dim: int, num_splits: int, dtype: DataType, kv_dtype: DataType
) -> None:
    np.random.seed(321)
    block_size = 16
    num_blocks_req = (seq_kv + block_size - 1) // block_size
    num_pool_blocks = num_blocks_req + 3
    block_table = np.random.permutation(num_pool_blocks)[:num_blocks_req].astype(np.int32)
    seq_lens = np.array([seq_kv], dtype=np.int32)

    q_f32 = np.random.uniform(-0.8, 0.8, size=(head_dim,)).astype(np.float32)
    k_f32 = np.random.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)
    v_f32 = np.random.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)

    if dtype == DataType.FP16:
        q_raw = q_f32.astype(np.float16)
        q_ref = q_raw.astype(np.float32)
        q_bytes = q_raw.tobytes()
    else:
        q_u16 = _fp32_to_bf16_u16(q_f32)
        q_ref = _bf16_u16_to_fp32(q_u16)
        q_bytes = q_u16.tobytes()

    k_scale, v_scale = (0.3, 0.4) if kv_dtype == DataType.FP8 else (1.0, 1.0)
    elem_bytes = 1 if kv_dtype == DataType.FP8 else 2
    k_pool = bytearray(num_pool_blocks * block_size * head_dim * elem_bytes)
    v_pool = bytearray(num_pool_blocks * block_size * head_dim * elem_bytes)

    if kv_dtype == DataType.FP8:
        k_u8 = np.array(
            [GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in k_f32.ravel()],
            dtype=np.uint8,
        ).reshape(seq_kv, head_dim)
        v_u8 = np.array(
            [GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in v_f32.ravel()],
            dtype=np.uint8,
        ).reshape(seq_kv, head_dim)
        k_ref = (
            np.array([GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in k_u8.ravel()], dtype=np.float32)
            .reshape(seq_kv, head_dim)
            * k_scale
        )
        v_ref = (
            np.array([GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in v_u8.ravel()], dtype=np.float32)
            .reshape(seq_kv, head_dim)
            * v_scale
        )
        k_toks, v_toks = k_u8, v_u8
    else:
        k_toks = _fp32_to_bf16_u16(k_f32)
        v_toks = _fp32_to_bf16_u16(v_f32)
        k_ref = _bf16_u16_to_fp32(k_toks)
        v_ref = _bf16_u16_to_fp32(v_toks)

    for tok in range(seq_kv):
        phys = int(block_table[tok // block_size])
        slot = tok % block_size
        off = (phys * block_size + slot) * head_dim * elem_bytes
        kb = k_toks[tok].tobytes()
        vb = v_toks[tok].tobytes()
        k_pool[off : off + len(kb)] = kb
        v_pool[off : off + len(vb)] = vb

    scale = 1.0 / math.sqrt(head_dim)
    scores = (k_ref @ q_ref) * scale
    probs = np.exp(scores - np.max(scores))
    probs = probs / np.sum(probs)
    ref_o = probs @ v_ref

    q_off = 0
    k_off = q_off + len(q_bytes)
    v_off = k_off + len(k_pool)
    bt_off = v_off + len(v_pool)
    sl_off = bt_off + len(block_table.tobytes())
    po_off = sl_off + len(seq_lens.tobytes())
    pm_off = po_off + num_splits * head_dim * 4
    pl_off = pm_off + num_splits * 4
    o_off = pl_off + num_splits * 4
    o_size = head_dim * 2

    vmem_bytes = bytearray(o_off + o_size)
    vmem_bytes[q_off:k_off] = q_bytes
    vmem_bytes[k_off:v_off] = k_pool
    vmem_bytes[v_off:bt_off] = v_pool
    vmem_bytes[bt_off:sl_off] = block_table.tobytes()
    vmem_bytes[sl_off:po_off] = seq_lens.tobytes()

    cfg = FlashDecodingConfig(
        head_dim=head_dim, num_waves=1, dtype=dtype, kv_dtype=kv_dtype, paged=True
    )
    scale_log2e = scale * math.log2(math.e) * k_scale

    for split_id in range(num_splits):
        vm = GcnVirtualMachine(104, 128, 64)
        for i in range(64):
            vm.v[0][i] = i
        vm.s[0] = 0
        vm.s[1] = 0
        vm.s[2] = split_id
        vm.s[3] = 0
        vm.s[4] = 0
        kernargs = struct.pack(
            "<QQQQQQQQIIIIff",
            q_off,
            k_off,
            v_off,
            po_off,
            pm_off,
            pl_off,
            bt_off,
            sl_off,
            num_blocks_req,
            1,
            1,
            num_splits,
            scale_log2e,
            v_scale,
        )
        if len(vm.smem.mem) < po_off:
            vm.smem.mem.extend(b"\x00" * (po_off - len(vm.smem.mem)))
        vm.smem.mem[0 : len(kernargs)] = kernargs
        vm.smem.mem[bt_off:po_off] = vmem_bytes[bt_off:po_off]
        vm.vmem.mem = vmem_bytes
        ctx = GpuContext()
        flash_decoding_split_kv(
            ctx, "fd_paged_split_vm", "gfx942", cfg, default_fd_paged_split_arguments()
        )
        vm.run(ctx)
        vmem_bytes = vm.vmem.mem

    vm2 = GcnVirtualMachine(104, 128, 64)
    for i in range(64):
        vm2.v[0][i] = i
    vm2.s[0] = 0; vm2.s[1] = 0; vm2.s[2] = 0; vm2.s[3] = 0; vm2.s[4] = 0
    kernargs2 = struct.pack("<QQQQIIII", po_off, pm_off, pl_off, o_off, 1, num_splits, head_dim, 0)
    vm2.smem.mem[0 : len(kernargs2)] = kernargs2
    vm2.vmem.mem = vmem_bytes
    ctx2 = GpuContext()
    flash_decoding_reduce(ctx2, "fd_paged_reduce_vm", "gfx942", cfg, default_fd_reduce_arguments())
    vm2.run(ctx2)

    raw_o = bytes(vm2.vmem.mem[o_off : o_off + o_size])
    if dtype == DataType.FP16:
        vm_o = np.frombuffer(raw_o, dtype=np.float16).astype(np.float32)
        atol, rtol = 5e-3, 5e-3
    else:
        vm_o = _bf16_u16_to_fp32(np.frombuffer(raw_o, dtype=np.uint16))
        atol, rtol = 2e-2, 2e-2
    np.testing.assert_allclose(vm_o, ref_o, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8])
def test_flash_decoding_paged_compile_co(tmp_path, kv_dtype: DataType) -> None:
    cfg = FlashDecodingConfig(
        head_dim=128, num_waves=4, dtype=DataType.BF16, kv_dtype=kv_dtype, paged=True
    )
    co_path = compile_flash_decoding_bundle(str(tmp_path), cfg, prefix=f"fd_paged_{kv_dtype.name}")
    with open(co_path, "rb") as f:
        assert f.read(4) == b"\x7fELF"


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8])
def test_flash_decoding_gqa4_vm(head_dim: int, kv_dtype: DataType) -> None:
    rng = np.random.default_rng(77 + head_dim)
    num_heads_q = 4
    num_heads_kv = 1
    seq_kv = 11
    num_splits = 2
    dtype = DataType.BF16

    q_f32 = rng.uniform(-0.8, 0.8, size=(num_heads_q, head_dim)).astype(np.float32)
    k_f32 = rng.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)
    v_f32 = rng.uniform(-0.8, 0.8, size=(seq_kv, head_dim)).astype(np.float32)

    q_u16 = _fp32_to_bf16_u16(q_f32)
    q_ref = _bf16_u16_to_fp32(q_u16)
    q_bytes = q_u16.tobytes()

    if kv_dtype == DataType.FP8:
        k_scale = float(np.max(np.abs(k_f32)) / 200.0)
        v_scale = float(np.max(np.abs(v_f32)) / 200.0)
        k_u8 = np.array(
            [GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in (k_f32 / k_scale).ravel()],
            dtype=np.uint8,
        ).reshape(seq_kv, head_dim)
        v_u8 = np.array(
            [GcnVirtualMachine._pack_fp8_e4m3_fnuz(float(x)) for x in (v_f32 / v_scale).ravel()],
            dtype=np.uint8,
        ).reshape(seq_kv, head_dim)
        k_bytes = k_u8.tobytes()
        v_bytes = v_u8.tobytes()
        k_ref = (
            np.array([GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in k_u8.ravel()], dtype=np.float32)
            .reshape(seq_kv, head_dim)
            * k_scale
        )
        v_ref = (
            np.array([GcnVirtualMachine._unpack_fp8_e4m3_fnuz(int(x)) for x in v_u8.ravel()], dtype=np.float32)
            .reshape(seq_kv, head_dim)
            * v_scale
        )
        atol, rtol = 3e-2, 3e-2
    else:
        k_scale, v_scale = 1.0, 1.0
        k_u16 = _fp32_to_bf16_u16(k_f32)
        v_u16 = _fp32_to_bf16_u16(v_f32)
        k_bytes = k_u16.tobytes()
        v_bytes = v_u16.tobytes()
        k_ref = _bf16_u16_to_fp32(k_u16)
        v_ref = _bf16_u16_to_fp32(v_u16)
        atol, rtol = 2e-2, 2e-2

    scale = 1.0 / math.sqrt(head_dim)
    scores = (q_ref @ k_ref.T) * scale
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ref_o = probs @ v_ref

    q_off = 0
    k_off = q_off + len(q_bytes)
    v_off = k_off + len(k_bytes)
    po_off = v_off + len(v_bytes)
    pm_off = po_off + num_heads_q * num_splits * head_dim * 4
    pl_off = pm_off + num_heads_q * num_splits * 4
    o_off = pl_off + num_heads_q * num_splits * 4
    o_size = num_heads_q * head_dim * 2

    vmem_bytes = bytearray(o_off + o_size)
    vmem_bytes[q_off:k_off] = q_bytes
    vmem_bytes[k_off:v_off] = k_bytes
    vmem_bytes[v_off:po_off] = v_bytes

    cfg = FlashDecodingConfig(
        head_dim=head_dim,
        num_waves=1,
        dtype=dtype,
        kv_dtype=kv_dtype,
        gqa_group_size=4,
    )
    scale_log2e = scale * math.log2(math.e) * k_scale

    for split_id in range(num_splits):
        vm = GcnVirtualMachine(104, 128, 64)
        for i in range(64):
            vm.v[0][i] = i
        vm.s[0] = 0; vm.s[1] = 0; vm.s[2] = split_id; vm.s[3] = 0; vm.s[4] = 0
        kernargs = struct.pack(
            "<QQQQQQIIIIff",
            q_off, k_off, v_off, po_off, pm_off, pl_off,
            seq_kv, num_heads_q, num_heads_kv, num_splits, scale_log2e, v_scale,
        )
        vm.smem.mem[0 : len(kernargs)] = kernargs
        vm.vmem.mem = vmem_bytes
        ctx = GpuContext()
        _, _, meta = flash_decoding_split_kv(
            ctx, "fd_gqa4_split_vm", "gfx942", cfg, default_fd_split_arguments()
        )
        assert meta.vgpr_count <= 128
        vm.run(ctx)
        vmem_bytes = vm.vmem.mem

    for hq in range(num_heads_q):
        vm2 = GcnVirtualMachine(104, 128, 64)
        for i in range(64):
            vm2.v[0][i] = i
        vm2.s[0] = 0; vm2.s[1] = 0; vm2.s[2] = 0; vm2.s[3] = hq; vm2.s[4] = 0
        kernargs2 = struct.pack(
            "<QQQQIIII", po_off, pm_off, pl_off, o_off, num_heads_q, num_splits, head_dim, 0
        )
        vm2.smem.mem[0 : len(kernargs2)] = kernargs2
        vm2.vmem.mem = vmem_bytes
        ctx2 = GpuContext()
        flash_decoding_reduce(ctx2, "fd_gqa4_reduce_vm", "gfx942", cfg, default_fd_reduce_arguments())
        vm2.run(ctx2)
        vmem_bytes = vm2.vmem.mem

    vm_o = _bf16_u16_to_fp32(np.frombuffer(bytes(vmem_bytes[o_off : o_off + o_size]), dtype=np.uint16))
    vm_o = vm_o.reshape(num_heads_q, head_dim)
    np.testing.assert_allclose(vm_o, ref_o, atol=atol, rtol=rtol)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8])
def test_flash_decoding_gqa4_compile_co(tmp_path, paged: bool, kv_dtype: DataType) -> None:
    cfg = FlashDecodingConfig(
        head_dim=128,
        num_waves=4,
        dtype=DataType.BF16,
        kv_dtype=kv_dtype,
        paged=paged,
        gqa_group_size=4,
    )
    ctx = GpuContext()
    args = default_fd_paged_split_arguments() if paged else default_fd_split_arguments()
    _, _, meta = flash_decoding_split_kv(ctx, "fd_gqa4_vgpr_chk", "gfx942", cfg, args)
    assert meta.vgpr_count <= 128, f"VGPR spilling risk: {meta.vgpr_count} > 128"
    co_path = compile_flash_decoding_bundle(
        str(tmp_path), cfg, prefix=f"fd_gqa4_p{int(paged)}_{kv_dtype.name}"
    )
    with open(co_path, "rb") as f:
        assert f.read(4) == b"\x7fELF"


@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8])
def test_fd_d256_softcap_vm(kv_dtype):
    _run_fd_vm(17, 256, 2, DataType.BF16, kv_dtype=kv_dtype, softcap=50.0)
