"""RDNA 4 BF16 WMMA prefill numerical tests."""

import math

import pytest

torch = pytest.importorskip("torch")
from pytorch_ext.fused_ops import wmma_flash_attention


@pytest.fixture(scope="module", autouse=True)
def gfx1201():
    if not torch.cuda.is_available():
        pytest.skip("requires ROCm with gfx1201")
    if getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    torch.manual_seed(1201)


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("causal,offset,window,softcap", [(True, 0, 0, 0), (True, 24, 19, 2), (False, 0, 0, 0)])
def test_wmma_prefill(d, causal, offset, window, softcap):
    q = torch.randn(2, 8, 39, d, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(2, 2, 65, d, device="cuda", dtype=q.dtype) for _ in range(2))
    v = v * 0.125
    scale = 1.2 / math.sqrt(d)
    actual = wmma_flash_attention(q, k, v, causal=causal, window_size=window,
                                  causal_offset=offset, softcap=softcap, scale=scale)
    q_pos = torch.arange(q.size(2), device=q.device) + offset
    k_pos = torch.arange(k.size(2), device=q.device)
    logits = (q.float() @ k.float().repeat_interleave(4, 1).transpose(-2, -1)) * scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    if causal:
        logits.masked_fill_(k_pos[None, :] > q_pos[:, None], -torch.inf)
    if window:
        logits.masked_fill_(k_pos[None, :] < q_pos[:, None] - window + 1, -torch.inf)
    ref = (logits.softmax(-1) @ v.float().repeat_interleave(4, 1)).bfloat16()
    assert (actual.float() - ref.float()).abs().max() < 3e-3
