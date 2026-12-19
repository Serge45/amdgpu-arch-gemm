"""Experimental native gfx12 FlashAttention-2 runtime."""

import struct

import torch
import torch.nn.functional as F

from generator.gfx12_flash_attention import Gfx12FlashAttention
from generator.target_spec import get_target_spec
from pytorch_ext.gfx12_asm import launch_assembly


def prefer_asm_prefill(q, k):
    """Automatic dispatch for the causal GQA shapes measured against ROCm SDPA."""
    return (
        q.dtype == torch.bfloat16
        and q.shape[0] == 1
        and 2048 <= q.shape[2] == k.shape[2]
        and (q.shape[1], k.shape[1], q.shape[3]) in ((28, 4, 128), (32, 8, 128), (32, 8, 64))
    )


def asm_flash_attention(q, k, v, *, causal=False, window_size=0, causal_offset=0,
                        softcap=0.0, scale=0.0, key_tiles=2):
    """Experimental native gfx12 FA2, with BF16 inputs and FP32 output."""
    if (not q.is_cuda or any(x.device != q.device or x.dtype != torch.bfloat16 or x.ndim != 4
                             for x in (q, k, v)) or
            k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1] or
            min(*q.shape, *k.shape) <= 0 or q.shape[1] % k.shape[1]):
        raise ValueError("expected BF16 [B,H,S,D] Q, K, V with matching batch, head dimension and GQA")
    target = get_target_spec(getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", ""))
    if target is None or target.isa_dialect != "gfx12":
        raise ValueError("gfx12 asm_flash_attention requires an RDNA 4 GPU")
    batch, heads, q_len, dim = q.shape
    kernel = Gfx12FlashAttention(dim, q_len, k.shape[2], heads // k.shape[1], causal,
                                 window_size, causal_offset, softcap, scale, key_tiles)
    if batch * heads >= 65536 or max(batch * heads * kernel.q_padded * dim * 4,
                                     batch * k.shape[1] * kernel.kv_padded * dim * 2) >= 2**32:
        raise ValueError("attention exceeds gfx12 kernel indexing bounds")

    def pad(x, length):
        padding = length - x.shape[2]
        return F.pad(x, (0, 0, 0, padding)).contiguous() if padding else x.contiguous()

    q_in = pad(q, kernel.q_padded)
    k_in = pad(k, kernel.kv_padded)
    v_in = pad(v, kernel.kv_padded)
    out = torch.empty((batch, heads, kernel.q_padded, dim), device=q.device, dtype=torch.float32)
    args = struct.pack("<4Q", *(x.data_ptr() for x in (q_in, k_in, v_in, out)))
    launch_assembly(kernel.assembly(target), kernel.name, target, q.device,
                    (kernel.q_padded // 16, batch * heads, 1), (32, 1, 1), args)
    return out[:, :, :q_len]
