"""PyTorch custom op bindings for amdgpu-arch-gemm gfx942 attention kernels."""

try:
    from pytorch_ext.llama_fused import FusedLlamaModel
except ImportError:
    FusedLlamaModel = None  # type: ignore[assignment,misc]
from pytorch_ext.fused_ops import wmma_flash_attention
from pytorch_ext.ops import (
    attention,
    choose_num_splits,
    flash_attention,
    flash_attention_varlen,
    flash_decoding,
    flash_decoding_fp8_kv,
    flash_decoding_paged,
    get_or_compile_fa2_co,
    get_or_compile_fd_co,
    get_or_compile_fd_paged_co,
)

__all__ = [
    "FusedLlamaModel",
    "attention",
    "choose_num_splits",
    "flash_attention",
    "flash_attention_varlen",
    "flash_decoding",
    "flash_decoding_fp8_kv",
    "flash_decoding_paged",
    "get_or_compile_fa2_co",
    "get_or_compile_fd_co",
    "get_or_compile_fd_paged_co",
    "wmma_flash_attention",
]
