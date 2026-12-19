"""Drop-in AMD Instinct (gfx942) Attention & Fused Llama kernels for PyTorch & HuggingFace."""

from __future__ import annotations

from amdgpu_arch.hf_wrapper import optimize
from amdgpu_arch.integrations import (
    can_use_amdgpu_arch_sdpa,
    detect_device_target,
    disable_sdpa_patch,
    enable_sdpa_patch,
    is_gfx942_device,
    register_transformers_attention,
    sdpa_kernel,
)

try:
    from amdgpu_arch.hf_wrapper import OptimizedLlamaForCausalLM
except ImportError:
    OptimizedLlamaForCausalLM = None  # type: ignore[assignment,misc]

from pytorch_ext import (
    FusedLlamaModel,
    attention,
    flash_attention,
    flash_attention_varlen,
    flash_decoding,
    flash_decoding_fp8_kv,
    flash_decoding_paged,
    wmma_flash_attention,
)

# Best-effort auto-registration so `attn_implementation="amdgpu_arch"` works right after `import amdgpu_arch`.
register_transformers_attention("amdgpu_arch")

__version__ = "0.1.0"

__all__ = [
    "FusedLlamaModel",
    "OptimizedLlamaForCausalLM",
    "__version__",
    "attention",
    "can_use_amdgpu_arch_sdpa",
    "detect_device_target",
    "disable_sdpa_patch",
    "enable_sdpa_patch",
    "flash_attention",
    "flash_attention_varlen",
    "flash_decoding",
    "flash_decoding_fp8_kv",
    "flash_decoding_paged",
    "wmma_flash_attention",
    "is_gfx942_device",
    "optimize",
    "register_transformers_attention",
    "sdpa_kernel",
]
