"""Drop-in PyTorch SDPA & HuggingFace transformers integrations for amdgpu_arch."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Callable, Iterator, Optional

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from generator.target_spec import TargetSpec, get_target_spec

_TARGET_CACHE: dict[int, Optional[TargetSpec]] = {}
_ORIG_SDPA: Optional[Callable[..., Any]] = None
_REGISTERED_TRANSFORMERS_NAMES: set[str] = set()


def detect_device_target(device: Any = None) -> Optional[TargetSpec]:
    """Return the TargetSpec for the given (or current) CUDA/ROCm device, or None."""
    if torch is None or not torch.cuda.is_available():
        return None
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return None
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if dev_idx in _TARGET_CACHE:
        return _TARGET_CACHE[dev_idx]
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        arch_name = str(getattr(props, "gcnArchName", "") or "")
        spec = get_target_spec(arch_name)
    except Exception:
        spec = None
    _TARGET_CACHE[dev_idx] = spec
    return spec


def is_gfx942_device(device: Any = None) -> bool:
    """Return True if the given (or current) CUDA/ROCm device is gfx942 (MI300X/MI325X)."""
    spec = detect_device_target(device)
    return spec is not None and spec.name == "gfx942"


def can_use_amdgpu_arch_sdpa(
    query: Any,
    key: Any,
    value: Any,
    attn_mask: Any = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> bool:
    """Check whether (query, key, value) can be safely dispatched to amdgpu_arch kernels."""
    if torch is None or query is None or key is None or value is None:
        return False
    if not (isinstance(query, torch.Tensor) and isinstance(key, torch.Tensor) and isinstance(value, torch.Tensor)):
        return False
    if not (query.is_cuda and key.device == query.device and value.device == query.device):
        return False
    spec = detect_device_target(query.device)
    if spec is None:
        return False
    seq_q = query.shape[2]
    if seq_q == 1 and not (spec.has_asm_fd or spec.has_hip_fd):
        return False
    if seq_q != 1 and not spec.has_asm_fa2:
        return False
    if query.requires_grad or key.requires_grad or value.requires_grad:
        return False
    if attn_mask is not None or dropout_p != 0.0:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        return False
    head_dim = query.shape[-1]
    if head_dim not in (64, 128, 256) or key.shape[-1] != head_dim or value.shape[-1] != head_dim:
        return False
    if key.shape[1] != value.shape[1] or key.shape[2] != value.shape[2]:
        return False
    if key.shape[1] <= 0 or query.shape[1] % key.shape[1] != 0:
        return False
    if seq_q != 1 and spec.isa_dialect == "gfx12":
        from pytorch_ext.gfx12_fa2 import prefer_asm_prefill

        if not is_causal or not prefer_asm_prefill(query, key):
            return False
    if query.dtype not in (torch.float16, torch.bfloat16):
        return False
    fp8_dt = getattr(torch, spec.torch_fp8_dtype_name, None)
    if seq_q == 1:
        if not ((key.dtype == query.dtype and value.dtype == query.dtype) or (fp8_dt is not None and key.dtype == fp8_dt and value.dtype == fp8_dt)):
            return False
    else:
        if key.dtype != query.dtype or value.dtype != query.dtype:
            return False
    if scale is not None:
        expected = 1.0 / math.sqrt(head_dim)
        if not math.isclose(float(scale), expected, rel_tol=1e-4, abs_tol=1e-6):
            return False
    if seq_q == 1 and key.shape[2] < 1:
        return False
    return True


def _sdpa_dispatch(
    query: Any,
    key: Any,
    value: Any,
    attn_mask: Any = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> Any:
    # PyTorch applies an upper-left causal mask to rectangular attention.
    causal_decode = is_causal and query.ndim == 4 and query.size(2) == 1 and key.size(2) != 1
    if not causal_decode and can_use_amdgpu_arch_sdpa(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    ):
        import pytorch_ext

        return pytorch_ext.attention(query, key, value, causal=bool(is_causal))
    assert _ORIG_SDPA is not None
    kwargs: dict[str, Any] = {
        "attn_mask": attn_mask,
        "dropout_p": dropout_p,
        "is_causal": is_causal,
    }
    if scale is not None:
        kwargs["scale"] = scale
    if enable_gqa:
        kwargs["enable_gqa"] = enable_gqa
    return _ORIG_SDPA(query, key, value, **kwargs)


def enable_sdpa_patch() -> None:
    """Globally patch F.scaled_dot_product_attention to use amdgpu_arch when eligible."""
    global _ORIG_SDPA
    if F is None:
        raise RuntimeError("PyTorch is required for enable_sdpa_patch()")
    if _ORIG_SDPA is None:
        _ORIG_SDPA = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _sdpa_dispatch


def disable_sdpa_patch() -> None:
    """Restore the original F.scaled_dot_product_attention."""
    global _ORIG_SDPA
    if F is not None and _ORIG_SDPA is not None:
        F.scaled_dot_product_attention = _ORIG_SDPA
        _ORIG_SDPA = None


@contextmanager
def sdpa_kernel() -> Iterator[None]:
    """Context manager routing eligible F.scaled_dot_product_attention calls to amdgpu_arch."""
    already_patched = _ORIG_SDPA is not None
    if not already_patched:
        enable_sdpa_patch()
    try:
        yield
    finally:
        if not already_patched:
            disable_sdpa_patch()


def _is_zero_decode_mask(attn_mask: Any, seq_q: int) -> bool:
    if attn_mask is None:
        return True
    if seq_q != 1 or torch is None or not isinstance(attn_mask, torch.Tensor):
        return False
    # For single-token decode without padding, HF may pass an all-zero additive mask or all-True bool mask.
    if attn_mask.dtype == torch.bool:
        return bool(attn_mask.all().item())
    return bool((attn_mask == 0).all().item())


def register_transformers_attention(name: str = "amdgpu_arch") -> bool:
    """Register `attn_implementation="amdgpu_arch"` with HuggingFace transformers."""
    if name in _REGISTERED_TRANSFORMERS_NAMES:
        return True
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
    except Exception:
        return False

    def amdgpu_arch_attention_forward(
        module: Any,
        query: Any,
        key: Any,
        value: Any,
        attention_mask: Any,
        scaling: Optional[float] = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ):
        is_causal = bool(getattr(module, "is_causal", True))
        seq_q = query.shape[2] if query.ndim == 4 else 0
        mask_ok = attention_mask is None or (seq_q == 1 and _is_zero_decode_mask(attention_mask, seq_q))
        if mask_ok and can_use_amdgpu_arch_sdpa(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=float(dropout),
            is_causal=is_causal,
            scale=scaling,
        ):
            import pytorch_ext

            out = pytorch_ext.attention(query, key, value, causal=is_causal)
            return out.transpose(1, 2).contiguous(), None
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling=scaling,
            dropout=dropout,
            **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS.register(name, amdgpu_arch_attention_forward)
    _REGISTERED_TRANSFORMERS_NAMES.add(name)
    return True
