"""PyTorch Custom Ops and JIT .co caching for gfx942 FlashAttention-2 & FlashDecoding."""

from __future__ import annotations

import math
import os
import struct
from typing import Tuple

from generator.config import DataType
from generator.flash_attention import FlashAttentionConfig, compile_fa2_kernel
from generator.flash_decoding import (
    FlashDecodingConfig,
    compile_flash_decoding_bundle,
)
from generator.target_spec import get_target_spec
from pytorch_ext.hip_driver import get_kernel_function, launch_kernel


def choose_num_splits(batch: int, num_heads_q: int, seq_kv: int) -> int:
    """Select Split-KV split count targeting >=64 KV tokens/split and ~512 total CTAs."""
    for s in (32, 16, 8, 4, 2, 1):
        if seq_kv // s >= 64 and batch * num_heads_q * (s // 2) < 512:
            return s
    return 1


def pack_fa2_kernargs(
    q_ptr: int,
    k_ptr: int,
    v_ptr: int,
    o_ptr: int,
    seq_q: int,
    seq_kv: int,
    num_heads_q: int,
    num_heads_kv: int,
    scale_log2e: float,
    causal: bool,
    window_size: int = 0,
    causal_offset: int = 0,
    softcap_log2e: float = 0.0,
    two_over_softcap: float = 0.0,
) -> bytes:
    """Pack 72-byte kernarg buffer for FlashAttention-2 Forward."""
    return struct.pack(
        "<QQQQIIIIfIIIff",
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        seq_q,
        seq_kv,
        num_heads_q,
        num_heads_kv,
        scale_log2e,
        int(causal),
        int(window_size),
        int(causal_offset),
        softcap_log2e,
        two_over_softcap,
    )


def pack_fd_split_kernargs(
    q_ptr: int,
    k_ptr: int,
    v_ptr: int,
    po_ptr: int,
    pm_ptr: int,
    pl_ptr: int,
    seq_kv: int,
    num_heads_q: int,
    num_heads_kv: int,
    num_splits: int,
    scale_log2e: float,
    v_scale: float = 1.0,
    softcap_log2e: float = 0.0,
    two_over_softcap: float = 0.0,
) -> bytes:
    """Pack 80-byte kernarg buffer for FlashDecoding Pass 1 (Split-KV)."""
    return struct.pack(
        "<QQQQQQIIIIffff",
        q_ptr,
        k_ptr,
        v_ptr,
        po_ptr,
        pm_ptr,
        pl_ptr,
        seq_kv,
        num_heads_q,
        num_heads_kv,
        num_splits,
        scale_log2e,
        v_scale,
        softcap_log2e,
        two_over_softcap,
    )


def pack_fd_reduce_kernargs(
    po_ptr: int,
    pm_ptr: int,
    pl_ptr: int,
    o_ptr: int,
    num_heads_q: int,
    num_splits: int,
    head_dim: int,
) -> bytes:
    """Pack 48-byte kernarg buffer for FlashDecoding Pass 2 (LSE Reduce)."""
    return struct.pack(
        "<QQQQIIII",
        po_ptr,
        pm_ptr,
        pl_ptr,
        o_ptr,
        num_heads_q,
        num_splits,
        head_dim,
        0,
    )


def pack_fd_paged_split_kernargs(
    q_ptr: int,
    k_ptr: int,
    v_ptr: int,
    po_ptr: int,
    pm_ptr: int,
    pl_ptr: int,
    bt_ptr: int,
    sl_ptr: int,
    max_num_blocks: int,
    num_heads_q: int,
    num_heads_kv: int,
    num_splits: int,
    scale_log2e: float,
    v_scale: float = 1.0,
    softcap_log2e: float = 0.0,
    two_over_softcap: float = 0.0,
) -> bytes:
    """Pack 96-byte kernarg buffer for Paged FlashDecoding Pass 1 (Split-KV)."""
    return struct.pack(
        "<QQQQQQQQIIIIffff",
        q_ptr,
        k_ptr,
        v_ptr,
        po_ptr,
        pm_ptr,
        pl_ptr,
        bt_ptr,
        sl_ptr,
        max_num_blocks,
        num_heads_q,
        num_heads_kv,
        num_splits,
        scale_log2e,
        v_scale,
        softcap_log2e,
        two_over_softcap,
    )


def get_cache_dir() -> str:
    """Return disk cache directory for compiled .co kernel objects."""
    return os.environ.get(
        "AMDGPU_ARCH_CACHE_DIR",
        os.path.join(os.path.expanduser("~"), ".cache", "amdgpu_arch_gemm"),
    )


_FA2_CO_CACHE: dict[tuple[str, int, DataType, int, int, int, str], Tuple[str, str]] = {}
_FD_CO_CACHE: dict[
    tuple[str, int, DataType, DataType, int, int, str], Tuple[str, str, str]
] = {}


def choose_fa2_tile(head_dim: int, dtype: DataType) -> Tuple[int, int, int]:
    """Select (block_r, block_c, q_tiles_per_wave) tile size for FlashAttention-2 Prefill."""
    if head_dim == 128 and dtype in (DataType.FP16, DataType.BF16, DataType.FP8):
        return (128, 64, 2)
    return (64, 64, 1)


def choose_gqa_group_size(num_heads_q: int, num_heads_kv: int, batch: int = 2) -> int:
    """Return GQA packing factor (4 when batch >= 2 and GQA ratio is divisible by 4, else 1)."""
    if (
        batch >= 2
        and num_heads_kv > 0
        and num_heads_q % num_heads_kv == 0
        and (num_heads_q // num_heads_kv) % 4 == 0
    ):
        return 4
    return 1


def get_or_compile_fa2_co(
    head_dim: int,
    dtype: DataType,
    block_r: int = 64,
    block_c: int = 64,
    arch: str = "gfx942",
    cache_dir: str | None = None,
    q_tiles_per_wave: int = 1,
) -> Tuple[str, str]:
    """Compile (or reuse cached) FlashAttention-2 .co and return (co_path, kernel_name)."""
    out_dir = cache_dir if cache_dir is not None else get_cache_dir()
    key = (out_dir, head_dim, dtype, block_r, block_c, q_tiles_per_wave, arch)
    cached = _FA2_CO_CACHE.get(key)
    if cached is not None:
        return cached
    q_tag = f"_q{q_tiles_per_wave}" if q_tiles_per_wave > 1 else ""
    kernel_name = f"fa2_fwd_{dtype.name.lower()}_d{head_dim}_r{block_r}_c{block_c}{q_tag}_v3_{arch}"
    co_path = os.path.join(out_dir, f"{kernel_name}.co")
    if not os.path.isfile(co_path):
        cfg = FlashAttentionConfig(
            head_dim=head_dim,
            block_r=block_r,
            block_c=block_c,
            dtype=dtype,
            arch=arch,
            q_tiles_per_wave=q_tiles_per_wave,
        )
        compile_fa2_kernel(kernel_name, cfg, out_dir)
    res = (co_path, kernel_name)
    _FA2_CO_CACHE[key] = res
    return res


def get_or_compile_fd_co(
    head_dim: int,
    dtype: DataType,
    kv_dtype: DataType | None = None,
    num_waves: int = 4,
    gqa_group_size: int = 1,
    arch: str = "gfx942",
    cache_dir: str | None = None,
) -> Tuple[str, str, str]:
    """Compile (or reuse cached) FlashDecoding .co and return (co_path, split_name, reduce_name)."""
    out_dir = cache_dir if cache_dir is not None else get_cache_dir()
    eff_kv = kv_dtype if kv_dtype is not None else dtype
    key = (out_dir, head_dim, dtype, eff_kv, num_waves, gqa_group_size, arch)
    cached = _FD_CO_CACHE.get(key)
    if cached is not None:
        return cached
    kv_tag = "_kvfp8" if eff_kv == DataType.FP8 else ""
    gqa_tag = f"_g{gqa_group_size}" if gqa_group_size > 1 else ""
    prefix = f"fd_{dtype.name.lower()}{kv_tag}{gqa_tag}_d{head_dim}_w{num_waves}_v2_{arch}"
    co_path = os.path.join(out_dir, f"{prefix}.co")
    split_name = "fd_split_kv"
    reduce_name = "fd_reduce"
    if not os.path.isfile(co_path):
        cfg = FlashDecodingConfig(
            head_dim=head_dim,
            num_waves=num_waves,
            dtype=dtype,
            kv_dtype=eff_kv,
            gqa_group_size=gqa_group_size,
            arch=arch,
        )
        compile_flash_decoding_bundle(
            out_dir,
            cfg,
            prefix=prefix,
            split_name=split_name,
            reduce_name=reduce_name,
        )
    res = (co_path, split_name, reduce_name)
    _FD_CO_CACHE[key] = res
    return res


_FD_PAGED_CO_CACHE: dict[
    tuple[str, int, DataType, DataType, int, int, str], Tuple[str, str, str]
] = {}


def get_or_compile_fd_paged_co(
    head_dim: int,
    dtype: DataType,
    kv_dtype: DataType | None = None,
    num_waves: int = 4,
    gqa_group_size: int = 1,
    arch: str = "gfx942",
    cache_dir: str | None = None,
) -> Tuple[str, str, str]:
    """Compile (or reuse cached) Paged FlashDecoding .co and return (co_path, split_name, reduce_name)."""
    out_dir = cache_dir if cache_dir is not None else get_cache_dir()
    eff_kv = kv_dtype if kv_dtype is not None else dtype
    key = (out_dir, head_dim, dtype, eff_kv, num_waves, gqa_group_size, arch)
    cached = _FD_PAGED_CO_CACHE.get(key)
    if cached is not None:
        return cached
    kv_tag = "_kvfp8" if eff_kv == DataType.FP8 else ""
    gqa_tag = f"_g{gqa_group_size}" if gqa_group_size > 1 else ""
    prefix = f"fd_paged_{dtype.name.lower()}{kv_tag}{gqa_tag}_d{head_dim}_w{num_waves}_v2_{arch}"
    co_path = os.path.join(out_dir, f"{prefix}.co")
    split_name = "fd_paged_split_kv"
    reduce_name = "fd_paged_reduce"
    if not os.path.isfile(co_path):
        cfg = FlashDecodingConfig(
            head_dim=head_dim,
            num_waves=num_waves,
            dtype=dtype,
            kv_dtype=eff_kv,
            paged=True,
            gqa_group_size=gqa_group_size,
            arch=arch,
        )
        compile_flash_decoding_bundle(
            out_dir,
            cfg,
            prefix=prefix,
            split_name=split_name,
            reduce_name=reduce_name,
        )
    res = (co_path, split_name, reduce_name)
    _FD_PAGED_CO_CACHE[key] = res
    return res


try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


if torch is not None:
    _FA2_DTYPE_MAP = {
        torch.float16: (DataType.FP16, torch.float16),
        torch.bfloat16: (DataType.BF16, torch.bfloat16),
    }
    _FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
        dt
        for name in ("float8_e4m3fnuz", "float8_e4m3fn")
        if (dt := getattr(torch, name, None)) is not None
    )
    for _fp8_dt in _FP8_DTYPES:
        _FA2_DTYPE_MAP[_fp8_dt] = (DataType.FP8, torch.float16)

    _FD_DTYPE_MAP = {
        torch.float16: DataType.FP16,
        torch.bfloat16: DataType.BF16,
    }
    _CPP_DTYPE_IDX: dict[torch.dtype, int] = {
        torch.float16: 0,
        torch.bfloat16: 1,
    }
    for _fp8_dt in _FP8_DTYPES:
        _CPP_DTYPE_IDX[_fp8_dt] = 2

    def _is_fp8_dtype(dt: torch.dtype) -> bool:
        return dt in _FP8_DTYPES

    def _detect_arch_for_tensor(t: torch.Tensor) -> str:
        from amdgpu_arch.integrations import detect_device_target

        spec = detect_device_target(t.device)
        return spec.name if spec is not None else "gfx942"

    _CPP_EXT = None
    _CPP_REGISTERED_FA2: set[tuple[int, int, torch.dtype]] = set()
    _CPP_REGISTERED_FD: set[tuple[int, int, torch.dtype, torch.dtype, int]] = set()
    _CPP_REGISTERED_FD_PAGED: set[tuple[int, int, torch.dtype, torch.dtype, int]] = set()
    if (
        os.environ.get("AMDGPU_ARCH_DISABLE_CPP_EXT") != "1"
        and os.path.isfile("/opt/rocm/include/hip/hip_runtime.h")
        and torch.cuda.is_available()
    ):
        from torch.utils.cpp_extension import load as _load_cpp_ext

        _cpp_src = os.path.join(os.path.dirname(__file__), "csrc", "amdgpu_arch_ops.cpp")
        _cpp_build_dir = os.path.join(get_cache_dir(), "cpp_ext")
        os.makedirs(_cpp_build_dir, exist_ok=True)
        _torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        _CPP_EXT = _load_cpp_ext(
            name="amdgpu_arch_cpp_ops",
            sources=[_cpp_src],
            build_directory=_cpp_build_dir,
            extra_cflags=["-O3", "-D__HIP_PLATFORM_AMD__"],
            extra_include_paths=["/opt/rocm/include"],
            extra_ldflags=[
                "-L/opt/rocm/lib",
                "-lamdhip64",
                f"-L{_torch_lib_dir}",
                "-lc10_hip",
                "-ltorch_hip",
            ],
            with_cuda=False,
            verbose=False,
        )

    _FD_WORKSPACE_CACHE: dict[
        tuple[int, int, int, int, int],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ] = {}

    def _validate_attention_tensors(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        require_decode: bool = False,
        allow_kv_fp8: bool = False,
    ) -> Tuple[int, int, int, int, int, int]:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                f"Expected 4D [B, H, S, D] tensors, got q={q.shape}, k={k.shape}, v={v.shape}"
            )
        batch, num_heads_q, seq_q, head_dim = q.shape
        k_b, num_heads_kv, seq_kv, k_d = k.shape
        v_b, v_h, v_s, v_d = v.shape
        if k_b != batch or v_b != batch:
            raise ValueError(f"Batch mismatch: q={batch}, k={k_b}, v={v_b}")
        if v_h != num_heads_kv or v_s != seq_kv:
            raise ValueError(f"K/V shape mismatch: k={k.shape}, v={v.shape}")
        if k_d != head_dim or v_d != head_dim:
            raise ValueError(f"Head dim mismatch: q={head_dim}, k={k_d}, v={v_d}")
        if head_dim not in (64, 128, 256):
            raise ValueError(f"Unsupported head_dim={head_dim}, expected 64, 128, or 256")
        if num_heads_q % num_heads_kv != 0:
            raise ValueError(
                f"num_heads_q ({num_heads_q}) must be divisible by num_heads_kv ({num_heads_kv})"
            )
        if allow_kv_fp8:
            if not _is_fp8_dtype(k.dtype) or v.dtype != k.dtype:
                raise ValueError(
                    f"FP8 KV flash_decoding requires matching FP8 K/V, got {k.dtype}, {v.dtype}"
                )
        elif k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError(
                f"Q, K, V must have matching dtypes, got {q.dtype}, {k.dtype}, {v.dtype}"
            )
        if k.device != q.device or v.device != q.device:
            raise ValueError(
                f"Q, K, V must be on the same device, got {q.device}, {k.device}, {v.device}"
            )
        if require_decode and seq_q != 1:
            raise ValueError(f"flash_decoding requires seq_q == 1, got {seq_q}")
        return batch, num_heads_q, num_heads_kv, seq_q, seq_kv, head_dim

    def _fake_flash_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool = False,
        window_size: int = 0,
        causal_offset: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
    ) -> torch.Tensor:
        if q.dtype not in _FA2_DTYPE_MAP:
            raise ValueError(f"Unsupported dtype={q.dtype} for flash_attention")
        _validate_attention_tensors(q, k, v, require_decode=False)
        if _CPP_EXT is not None and q.device.type == "cuda":
            _ensure_cpp_fa2_registered(q)
        _, out_dtype = _FA2_DTYPE_MAP[q.dtype]
        return torch.empty_like(q, dtype=out_dtype)

    def _fake_flash_decoding(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_splits: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
    ) -> torch.Tensor:
        if q.dtype not in _FD_DTYPE_MAP:
            raise ValueError(f"Unsupported dtype={q.dtype} for flash_decoding")
        _validate_attention_tensors(q, k, v, require_decode=True)
        if _CPP_EXT is not None and q.device.type == "cuda":
            gqa_g = choose_gqa_group_size(q.shape[1], k.shape[1], batch=q.shape[0])
            _ensure_cpp_fd_registered(q, q.dtype, _FD_DTYPE_MAP[q.dtype], gqa_g)
        return torch.empty_like(q)

    def _fake_flash_decoding_fp8_kv(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        num_splits: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
    ) -> torch.Tensor:
        if q.dtype not in _FD_DTYPE_MAP:
            raise ValueError(f"Unsupported Q dtype={q.dtype} for flash_decoding_fp8_kv")
        _validate_attention_tensors(q, k, v, require_decode=True, allow_kv_fp8=True)
        if _CPP_EXT is not None and q.device.type == "cuda":
            gqa_g = choose_gqa_group_size(q.shape[1], k.shape[1], batch=q.shape[0])
            _ensure_cpp_fd_registered(q, k.dtype, DataType.FP8, gqa_g)
        return torch.empty_like(q)

    def _fake_flash_decoding_paged(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        num_splits: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
    ) -> torch.Tensor:
        if q.dtype not in _FD_DTYPE_MAP:
            raise ValueError(f"Unsupported Q dtype={q.dtype} for flash_decoding_paged")
        if _CPP_EXT is not None and q.device.type == "cuda":
            kv_dt = DataType.FP8 if _is_fp8_dtype(k_cache.dtype) else _FD_DTYPE_MAP[k_cache.dtype]
            gqa_g = choose_gqa_group_size(q.shape[1], k_cache.shape[1], batch=q.shape[0])
            _ensure_cpp_fd_paged_registered(q, k_cache.dtype, kv_dt, gqa_g)
        return torch.empty_like(q)

    if _CPP_EXT is not None:
        torch.library.register_fake("amdgpu_arch::flash_attention", _fake_flash_attention)
        torch.library.register_fake("amdgpu_arch::flash_decoding", _fake_flash_decoding)
        torch.library.register_fake(
            "amdgpu_arch::flash_decoding_fp8_kv", _fake_flash_decoding_fp8_kv
        )
        torch.library.register_fake(
            "amdgpu_arch::flash_decoding_paged", _fake_flash_decoding_paged
        )
    else:

        @torch.library.custom_op("amdgpu_arch::flash_attention", mutates_args=())
        def _flash_attention_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            causal: bool = False,
            window_size: int = 0,
            causal_offset: int = 0,
            softcap: float = 0.0,
            scale: float = 0.0,
        ) -> torch.Tensor:
            if q.dtype not in _FA2_DTYPE_MAP:
                raise ValueError(
                    f"Unsupported dtype={q.dtype} for flash_attention; expected FP16, BF16, or FP8 E4M3FNUZ"
                )
            if not q.is_cuda:
                raise ValueError(f"flash_attention requires a GPU tensor, got {q.device}")
            batch, num_heads_q, num_heads_kv, seq_q, seq_kv, head_dim = (
                _validate_attention_tensors(q, k, v, require_decode=False)
            )
            data_type, out_dtype = _FA2_DTYPE_MAP[q.dtype]

            q_c = q.contiguous()
            k_c = k.contiguous()
            v_c = v.contiguous()
            o = torch.empty(
                (batch, num_heads_q, seq_q, head_dim), device=q.device, dtype=out_dtype
            )

            block_r, block_c, q_tiles_per_wave = choose_fa2_tile(head_dim, data_type)
            if causal and head_dim == 128:
                large_wgs = batch * num_heads_q * ((seq_q + block_r - 1) // block_r)
                if data_type in (DataType.FP16, DataType.BF16) and large_wgs <= 512:
                    block_r, block_c, q_tiles_per_wave = 64, 64, 1
                elif data_type == DataType.FP8 and large_wgs <= 1024:
                    block_r, block_c, q_tiles_per_wave = 128, 128, 2
            co_path, kernel_name = get_or_compile_fa2_co(
                head_dim=head_dim,
                dtype=data_type,
                block_r=block_r,
                block_c=block_c,
                q_tiles_per_wave=q_tiles_per_wave,
            )
            dev_idx = q.device.index if q.device.index is not None else 0
            fn = get_kernel_function(co_path, kernel_name, device_idx=dev_idx)

            eff_scale = scale if scale > 0.0 else (1.0 / math.sqrt(head_dim))
            log2e = math.log2(math.e)
            scale_log2e = eff_scale * log2e
            softcap_log2e = (softcap * log2e) if softcap > 0.0 else 0.0
            two_over_softcap = (2.0 / softcap) if softcap > 0.0 else 0.0
            kernargs = pack_fa2_kernargs(
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                o.data_ptr(),
                seq_q,
                seq_kv,
                num_heads_q,
                num_heads_kv,
                scale_log2e,
                causal,
                window_size=window_size,
                causal_offset=causal_offset,
                softcap_log2e=softcap_log2e,
                two_over_softcap=two_over_softcap,
            )
            stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
            grid = (num_heads_q, batch, (seq_q + block_r - 1) // block_r)
            block = ((block_r // (16 * q_tiles_per_wave)) * 64, 1, 1)
            launch_kernel(
                fn, grid=grid, block=block, kernargs=kernargs, stream_ptr=stream_ptr
            )
            return o

        _flash_attention_op.register_fake(_fake_flash_attention)

        def _launch_flash_decoding(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            kv_data_type: DataType,
            k_scale: float,
            v_scale: float,
            num_splits: int,
            softcap: float = 0.0,
            scale: float = 0.0,
        ) -> torch.Tensor:
            if q.dtype not in _FD_DTYPE_MAP:
                raise ValueError(
                    f"Unsupported dtype={q.dtype} for flash_decoding; expected FP16 or BF16"
                )
            if not q.is_cuda:
                raise ValueError(f"flash_decoding requires a GPU tensor, got {q.device}")
            batch, num_heads_q, num_heads_kv, _, seq_kv, head_dim = (
                _validate_attention_tensors(
                    q, k, v, require_decode=True, allow_kv_fp8=(kv_data_type == DataType.FP8)
                )
            )
            data_type = _FD_DTYPE_MAP[q.dtype]

            gqa_g = choose_gqa_group_size(num_heads_q, num_heads_kv, batch=batch)
            eff_heads = num_heads_q // gqa_g
            splits = (
                num_splits if num_splits > 0 else choose_num_splits(batch, eff_heads, seq_kv)
            )
            q_c = q.contiguous()
            k_c = k.contiguous()
            v_c = v.contiguous()

            dev_idx = q.device.index if q.device.index is not None else 0
            ws_key = (dev_idx, batch, num_heads_q, splits, head_dim)
            ws = _FD_WORKSPACE_CACHE.get(ws_key)
            if ws is None:
                partial_o = torch.empty(
                    (batch, num_heads_q, splits, head_dim), device=q.device, dtype=torch.float32
                )
                partial_m = torch.empty(
                    (batch, num_heads_q, splits), device=q.device, dtype=torch.float32
                )
                partial_l = torch.empty(
                    (batch, num_heads_q, splits), device=q.device, dtype=torch.float32
                )
                ws = (partial_o, partial_m, partial_l)
                _FD_WORKSPACE_CACHE[ws_key] = ws
            else:
                partial_o, partial_m, partial_l = ws
            o = torch.empty((batch, num_heads_q, 1, head_dim), device=q.device, dtype=q.dtype)

            num_waves = 4
            co_path, split_name, reduce_name = get_or_compile_fd_co(
                head_dim=head_dim,
                dtype=data_type,
                kv_dtype=kv_data_type,
                num_waves=num_waves,
                gqa_group_size=gqa_g,
            )
            fn_split = get_kernel_function(co_path, split_name, device_idx=dev_idx)
            fn_reduce = get_kernel_function(co_path, reduce_name, device_idx=dev_idx)

            eff_scale = scale if scale > 0.0 else (1.0 / math.sqrt(head_dim))
            log2e = math.log2(math.e)
            scale_log2e = eff_scale * log2e * k_scale
            softcap_log2e = (softcap * log2e) if softcap > 0.0 else 0.0
            two_over_softcap = (2.0 / softcap) if softcap > 0.0 else 0.0
            stream_ptr = torch.cuda.current_stream(q.device).cuda_stream

            split_args = pack_fd_split_kernargs(
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                partial_o.data_ptr(),
                partial_m.data_ptr(),
                partial_l.data_ptr(),
                seq_kv,
                num_heads_q,
                num_heads_kv,
                splits,
                scale_log2e,
                v_scale=v_scale,
                softcap_log2e=softcap_log2e,
                two_over_softcap=two_over_softcap,
            )
            launch_kernel(
                fn_split,
                grid=(splits, eff_heads, batch),
                block=(num_waves * 64, 1, 1),
                kernargs=split_args,
                stream_ptr=stream_ptr,
            )

            reduce_args = pack_fd_reduce_kernargs(
                partial_o.data_ptr(),
                partial_m.data_ptr(),
                partial_l.data_ptr(),
                o.data_ptr(),
                num_heads_q,
                splits,
                head_dim,
            )
            launch_kernel(
                fn_reduce,
                grid=(1, num_heads_q, batch),
                block=(64, 1, 1),
                kernargs=reduce_args,
                stream_ptr=stream_ptr,
            )
            return o

        @torch.library.custom_op("amdgpu_arch::flash_decoding", mutates_args=())
        def _flash_decoding_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            num_splits: int = 0,
            softcap: float = 0.0,
            scale: float = 0.0,
        ) -> torch.Tensor:
            if q.dtype not in _FD_DTYPE_MAP:
                raise ValueError(
                    f"Unsupported dtype={q.dtype} for flash_decoding; expected FP16 or BF16"
                )
            return _launch_flash_decoding(
                q,
                k,
                v,
                kv_data_type=_FD_DTYPE_MAP[q.dtype],
                k_scale=1.0,
                v_scale=1.0,
                num_splits=num_splits,
                softcap=softcap,
                scale=scale,
            )

        _flash_decoding_op.register_fake(_fake_flash_decoding)

        @torch.library.custom_op("amdgpu_arch::flash_decoding_fp8_kv", mutates_args=())
        def _flash_decoding_fp8_kv_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            k_scale: float = 1.0,
            v_scale: float = 1.0,
            num_splits: int = 0,
            softcap: float = 0.0,
            scale: float = 0.0,
        ) -> torch.Tensor:
            return _launch_flash_decoding(
                q,
                k,
                v,
                kv_data_type=DataType.FP8,
                k_scale=k_scale,
                v_scale=v_scale,
                num_splits=num_splits,
                softcap=softcap,
                scale=scale,
            )

        _flash_decoding_fp8_kv_op.register_fake(_fake_flash_decoding_fp8_kv)

        @torch.library.custom_op("amdgpu_arch::flash_decoding_paged", mutates_args=())
        def _flash_decoding_paged_op(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
            block_table: torch.Tensor,
            seq_lens: torch.Tensor,
            k_scale: float = 1.0,
            v_scale: float = 1.0,
            num_splits: int = 0,
            softcap: float = 0.0,
            scale: float = 0.0,
        ) -> torch.Tensor:
            batch, num_heads_q, _, head_dim = q.shape
            num_heads_kv = k_cache.shape[1]
            max_num_blocks = block_table.shape[1]
            data_type = _FD_DTYPE_MAP[q.dtype]
            kv_dt = DataType.FP8 if _is_fp8_dtype(k_cache.dtype) else _FD_DTYPE_MAP[k_cache.dtype]
            gqa_g = choose_gqa_group_size(num_heads_q, num_heads_kv, batch=batch)
            eff_heads = num_heads_q // gqa_g
            splits = num_splits if num_splits > 0 else choose_num_splits(batch, eff_heads, max_num_blocks * 16)
            dev_idx = q.device.index if q.device.index is not None else 0
            ws_key = (dev_idx, batch, num_heads_q, splits, head_dim)
            ws = _FD_WORKSPACE_CACHE.get(ws_key)
            if ws is None:
                ws = (
                    torch.empty((batch, num_heads_q, splits, head_dim), device=q.device, dtype=torch.float32),
                    torch.empty((batch, num_heads_q, splits), device=q.device, dtype=torch.float32),
                    torch.empty((batch, num_heads_q, splits), device=q.device, dtype=torch.float32),
                )
                _FD_WORKSPACE_CACHE[ws_key] = ws
            partial_o, partial_m, partial_l = ws
            o = torch.empty_like(q)
            co_path, split_name, reduce_name = get_or_compile_fd_paged_co(
                head_dim=head_dim, dtype=data_type, kv_dtype=kv_dt, gqa_group_size=gqa_g
            )
            fn_split = get_kernel_function(co_path, split_name, device_idx=dev_idx)
            fn_reduce = get_kernel_function(co_path, reduce_name, device_idx=dev_idx)
            eff_scale = scale if scale > 0.0 else (1.0 / math.sqrt(head_dim))
            log2e = math.log2(math.e)
            scale_log2e = eff_scale * log2e * k_scale
            softcap_log2e = (softcap * log2e) if softcap > 0.0 else 0.0
            two_over_softcap = (2.0 / softcap) if softcap > 0.0 else 0.0
            stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
            split_args = pack_fd_paged_split_kernargs(
                q.contiguous().data_ptr(), k_cache.contiguous().data_ptr(), v_cache.contiguous().data_ptr(),
                partial_o.data_ptr(), partial_m.data_ptr(), partial_l.data_ptr(),
                block_table.contiguous().data_ptr(), seq_lens.contiguous().data_ptr(),
                max_num_blocks, num_heads_q, num_heads_kv, splits, scale_log2e, v_scale=v_scale,
                softcap_log2e=softcap_log2e, two_over_softcap=two_over_softcap,
            )
            launch_kernel(fn_split, grid=(splits, eff_heads, batch), block=(256, 1, 1), kernargs=split_args, stream_ptr=stream_ptr)
            reduce_args = pack_fd_reduce_kernargs(partial_o.data_ptr(), partial_m.data_ptr(), partial_l.data_ptr(), o.data_ptr(), num_heads_q, splits, head_dim)
            launch_kernel(fn_reduce, grid=(1, num_heads_q, batch), block=(64, 1, 1), kernargs=reduce_args, stream_ptr=stream_ptr)
            return o

        _flash_decoding_paged_op.register_fake(_fake_flash_decoding_paged)

    def _ensure_cpp_fa2_registered(q: torch.Tensor) -> None:
        dev_idx = q.device.index if q.device.index is not None else 0
        head_dim = q.shape[3]
        key = (dev_idx, head_dim, q.dtype)
        if key not in _CPP_REGISTERED_FA2:
            arch = _detect_arch_for_tensor(q)
            data_type, _ = _FA2_DTYPE_MAP[q.dtype]
            block_r, block_c, q_tiles_per_wave = choose_fa2_tile(head_dim, data_type)
            block_x = (block_r // (16 * q_tiles_per_wave)) * 64
            co_path, kernel_name = get_or_compile_fa2_co(
                head_dim=head_dim,
                dtype=data_type,
                block_r=block_r,
                block_c=block_c,
                q_tiles_per_wave=q_tiles_per_wave,
                arch=arch,
            )
            _CPP_EXT.register_fa2_kernel(
                dev_idx, head_dim, _CPP_DTYPE_IDX[q.dtype], block_r, block_x, co_path, kernel_name
            )
            if head_dim == 128 and data_type in (DataType.FP16, DataType.BF16):
                sm_co, sm_name = get_or_compile_fa2_co(
                    head_dim=head_dim,
                    dtype=data_type,
                    block_r=64,
                    block_c=64,
                    q_tiles_per_wave=1,
                    arch=arch,
                )
                _CPP_EXT.register_fa2_small_kernel(
                    dev_idx, head_dim, _CPP_DTYPE_IDX[q.dtype], 64, 256, sm_co, sm_name
                )
            elif head_dim == 128 and data_type == DataType.FP8:
                sm_co, sm_name = get_or_compile_fa2_co(
                    head_dim=head_dim,
                    dtype=data_type,
                    block_r=128,
                    block_c=128,
                    q_tiles_per_wave=2,
                    arch=arch,
                )
                _CPP_EXT.register_fa2_small_kernel(
                    dev_idx, head_dim, _CPP_DTYPE_IDX[q.dtype], 128, 256, sm_co, sm_name
                )
            _CPP_REGISTERED_FA2.add(key)

    def _ensure_cpp_fd_registered(
        q: torch.Tensor, kv_dtype: torch.dtype, kv_data_type: DataType, gqa_group_size: int
    ) -> None:
        dev_idx = q.device.index if q.device.index is not None else 0
        head_dim = q.shape[3]
        key = (dev_idx, head_dim, q.dtype, kv_dtype, gqa_group_size)
        if key not in _CPP_REGISTERED_FD:
            co_path, split_name, reduce_name = get_or_compile_fd_co(
                head_dim=head_dim,
                dtype=_FD_DTYPE_MAP[q.dtype],
                kv_dtype=kv_data_type,
                gqa_group_size=gqa_group_size,
                arch=_detect_arch_for_tensor(q),
            )
            _CPP_EXT.register_fd_kernel(
                dev_idx,
                head_dim,
                _CPP_DTYPE_IDX[q.dtype],
                _CPP_DTYPE_IDX[kv_dtype],
                gqa_group_size,
                co_path,
                split_name,
                reduce_name,
            )
            _CPP_REGISTERED_FD.add(key)

    def _ensure_cpp_fd_paged_registered(
        q: torch.Tensor, kv_dtype: torch.dtype, kv_data_type: DataType, gqa_group_size: int
    ) -> None:
        dev_idx = q.device.index if q.device.index is not None else 0
        head_dim = q.shape[3]
        key = (dev_idx, head_dim, q.dtype, kv_dtype, gqa_group_size)
        if key not in _CPP_REGISTERED_FD_PAGED:
            co_path, split_name, reduce_name = get_or_compile_fd_paged_co(
                head_dim=head_dim,
                dtype=_FD_DTYPE_MAP[q.dtype],
                kv_dtype=kv_data_type,
                gqa_group_size=gqa_group_size,
                arch=_detect_arch_for_tensor(q),
            )
            _CPP_EXT.register_fd_paged_kernel(
                dev_idx,
                head_dim,
                _CPP_DTYPE_IDX[q.dtype],
                _CPP_DTYPE_IDX[kv_dtype],
                gqa_group_size,
                co_path,
                split_name,
                reduce_name,
            )
            _CPP_REGISTERED_FD_PAGED.add(key)

    @torch.library.custom_op("amdgpu_arch::gfx12_flash_attention", mutates_args=())
    def _gfx12_flash_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        window_size: int,
        causal_offset: int,
        softcap: float,
        scale: float,
    ) -> torch.Tensor:
        from pytorch_ext.gfx12_fa2 import asm_flash_attention

        result = asm_flash_attention(q, k, v, causal=causal, window_size=window_size,
                                     causal_offset=causal_offset, softcap=softcap, scale=scale)
        return result.to(q.dtype, memory_format=torch.contiguous_format)

    @_gfx12_flash_attention.register_fake
    def _fake_gfx12_flash_attention(q, k, v, causal, window_size, causal_offset, softcap, scale):
        return torch.empty_like(q, memory_format=torch.contiguous_format)

    def flash_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool = False,
        window_size: int = 0,
        causal_offset: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
    ) -> torch.Tensor:
        """FlashAttention-2 Forward custom op for [B, H, S, D] tensors."""
        target = get_target_spec(_detect_arch_for_tensor(q)) if q.is_cuda else None
        if target is not None and target.isa_dialect == "gfx12" and target.has_asm_fa2:
            return _gfx12_flash_attention(q, k, v, causal, window_size, causal_offset, softcap, scale)
        if _CPP_EXT is not None and q.is_cuda and not torch.compiler.is_compiling():
            _ensure_cpp_fa2_registered(q)
        return torch.ops.amdgpu_arch.flash_attention(
            q, k, v, causal, window_size, causal_offset, softcap, scale
        )

    def flash_attention_varlen(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int = 0,
        max_seqlen_k: int = 0,
        causal: bool = True,
        window_size: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
    ) -> torch.Tensor:
        """Variable-length packed [total_q, H_q, D] FlashAttention-2 Forward."""
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError(
                f"flash_attention_varlen expects 3D [total_tokens, H, D] tensors, got q={q.shape}, k={k.shape}, v={v.shape}"
            )
        cu_q_list = cu_seqlens_q.tolist()
        cu_k_list = cu_seqlens_k.tolist()
        if len(cu_q_list) != len(cu_k_list) or len(cu_q_list) < 2:
            raise ValueError("cu_seqlens_q and cu_seqlens_k must have matching length >= 2")
        out_dtype = torch.float16 if _is_fp8_dtype(q.dtype) else q.dtype
        out = torch.empty(q.shape, device=q.device, dtype=out_dtype)
        for i in range(len(cu_q_list) - 1):
            qs, qe = int(cu_q_list[i]), int(cu_q_list[i + 1])
            ks, ke = int(cu_k_list[i]), int(cu_k_list[i + 1])
            sq, skv = qe - qs, ke - ks
            if sq <= 0 or skv <= 0:
                continue
            qi = q[qs:qe].transpose(0, 1).unsqueeze(0).contiguous()
            ki = k[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
            vi = v[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
            coff = max(0, skv - sq) if causal else 0
            oi = flash_attention(
                qi,
                ki,
                vi,
                causal=causal,
                window_size=window_size,
                causal_offset=coff,
                softcap=softcap,
                scale=scale,
            )
            out[qs:qe].copy_(oi.squeeze(0).transpose(0, 1))
        return out

    def _has_hip_fd(q: torch.Tensor) -> bool:
        from amdgpu_arch.integrations import detect_device_target

        return q.is_cuda and (spec := detect_device_target(q.device)) is not None and spec.has_hip_fd

    def flash_decoding(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_splits: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
        window_size: int = 0,
    ) -> torch.Tensor:
        """Two-Pass Split-KV FlashDecoding custom op for [B, H, 1, D] queries."""
        if not torch.compiler.is_compiling() and _has_hip_fd(q):
            from pytorch_ext.fused_ops import hip_flash_decode

            return hip_flash_decode(
                q, k, v, num_splits=num_splits, softcap=softcap, scale=scale, window_size=window_size
            )
        if window_size < 0:
            raise ValueError("window_size must be nonnegative")
        if window_size > 0:
            k, v = k[:, :, -window_size:], v[:, :, -window_size:]
        if _CPP_EXT is not None and q.is_cuda and not torch.compiler.is_compiling():
            gqa_g = choose_gqa_group_size(q.shape[1], k.shape[1], batch=q.shape[0])
            _ensure_cpp_fd_registered(q, q.dtype, _FD_DTYPE_MAP[q.dtype], gqa_g)
        return torch.ops.amdgpu_arch.flash_decoding(
            q, k, v, num_splits, softcap, scale
        )

    def flash_decoding_fp8_kv(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        num_splits: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
        window_size: int = 0,
    ) -> torch.Tensor:
        """Two-Pass Split-KV FlashDecoding with FP8 E4M3FNUZ KV-Cache."""
        if not torch.compiler.is_compiling() and _has_hip_fd(q):
            from pytorch_ext.fused_ops import hip_flash_decode

            return hip_flash_decode(
                q, k, v, k_scale=k_scale, v_scale=v_scale, num_splits=num_splits,
                softcap=softcap, scale=scale, window_size=window_size
            )
        if window_size < 0:
            raise ValueError("window_size must be nonnegative")
        if window_size > 0:
            k, v = k[:, :, -window_size:], v[:, :, -window_size:]
        if _CPP_EXT is not None and q.is_cuda and not torch.compiler.is_compiling():
            gqa_g = choose_gqa_group_size(q.shape[1], k.shape[1], batch=q.shape[0])
            _ensure_cpp_fd_registered(q, k.dtype, DataType.FP8, gqa_g)
        return torch.ops.amdgpu_arch.flash_decoding_fp8_kv(
            q, k, v, k_scale, v_scale, num_splits, softcap, scale
        )

    def flash_decoding_paged(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        num_splits: int = 0,
        softcap: float = 0.0,
        scale: float = 0.0,
        window_size: int = 0,
    ) -> torch.Tensor:
        """PagedAttention Split-KV FlashDecoding (block_size=16, varlen seq_lens, BF16/FP16 or FP8 KV)."""
        if not torch.compiler.is_compiling() and _has_hip_fd(q):
            from pytorch_ext.fused_ops import hip_flash_decode

            return hip_flash_decode(
                q, k_cache, v_cache, table=block_table, lengths=seq_lens, k_scale=k_scale,
                v_scale=v_scale, num_splits=num_splits, softcap=softcap, scale=scale, window_size=window_size
            )
        if window_size != 0:
            raise ValueError("paged sliding windows require HIP FlashDecoding support")
        if _CPP_EXT is not None and q.is_cuda and not torch.compiler.is_compiling():
            kv_dt = DataType.FP8 if _is_fp8_dtype(k_cache.dtype) else _FD_DTYPE_MAP[k_cache.dtype]
            gqa_g = choose_gqa_group_size(q.shape[1], k_cache.shape[1], batch=q.shape[0])
            _ensure_cpp_fd_paged_registered(q, k_cache.dtype, kv_dt, gqa_g)
        return torch.ops.amdgpu_arch.flash_decoding_paged(
            q, k_cache, v_cache, block_table, seq_lens, k_scale, v_scale, num_splits, softcap, scale
        )

    def attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False
    ) -> torch.Tensor:
        """Unified attention entry point: auto-routes S_q==1 to FlashDecoding (BF16/FP16 or FP8 KV)."""
        if q.ndim == 4 and q.shape[2] == 1 and q.dtype in _FD_DTYPE_MAP:
            if _is_fp8_dtype(k.dtype):
                return flash_decoding_fp8_kv(q, k, v)
            return flash_decoding(q, k, v)
        return flash_attention(q, k, v, causal=causal)
else:

    def flash_attention(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required to call pytorch_ext.flash_attention")

    def flash_attention_varlen(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required to call pytorch_ext.flash_attention_varlen")

    def flash_decoding(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required to call pytorch_ext.flash_decoding")

    def flash_decoding_fp8_kv(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required to call pytorch_ext.flash_decoding_fp8_kv")

    def flash_decoding_paged(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required to call pytorch_ext.flash_decoding_paged")

    def attention(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required to call pytorch_ext.attention")
