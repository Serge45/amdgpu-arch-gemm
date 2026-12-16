"""PyTorch custom op bindings for amdgpu-arch-gemm gfx942 attention kernels."""

from pytorch_ext.ops import (
    attention,
    choose_num_splits,
    flash_attention,
    flash_decoding,
    flash_decoding_fp8_kv,
    get_or_compile_fa2_co,
    get_or_compile_fd_co,
)

__all__ = [
    "attention",
    "choose_num_splits",
    "flash_attention",
    "flash_decoding",
    "flash_decoding_fp8_kv",
    "get_or_compile_fa2_co",
    "get_or_compile_fd_co",
]
