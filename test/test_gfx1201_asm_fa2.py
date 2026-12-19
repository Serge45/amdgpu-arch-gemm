"""Compare the native Wave32 attention code object against FP32 PyTorch."""

import pytest


@pytest.fixture(scope="module")
def gpu():
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires gfx1201")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    return torch


def check_attention(torch, *, dim, q_len, kv_len, heads, kv_heads, batch=1, **kwargs):
    from pytorch_ext.gfx12_fa2 import asm_flash_attention

    rng = torch.Generator(device="cuda").manual_seed(117)
    q = torch.randn(batch, heads, q_len, dim, dtype=torch.bfloat16, device="cuda", generator=rng)
    k, v = (torch.randn(batch, kv_heads, kv_len, dim, dtype=q.dtype, device=q.device, generator=rng)
            for _ in range(2))
    q_pos = torch.arange(q_len, device=q.device) + kwargs.get("causal_offset", 0)
    k_pos = torch.arange(kv_len, device=q.device)
    mask = torch.ones(q_len, kv_len, device=q.device, dtype=torch.bool)
    if kwargs.get("causal"):
        mask &= k_pos[None, :] <= q_pos[:, None]
    if kwargs.get("window_size"):
        mask &= k_pos[None, :] >= q_pos[:, None] - kwargs["window_size"] + 1
    scale = kwargs.get("scale", dim**-0.5)
    group = heads // kv_heads
    scores = q.float() @ k.repeat_interleave(group, 1).float().transpose(-2, -1)
    scores *= scale
    if kwargs.get("softcap"):
        cap = kwargs["softcap"]
        scores = torch.tanh(scores / cap) * cap
    scores.masked_fill_(~mask, float("-inf"))
    expected = scores.softmax(dim=-1).nan_to_num() @ v.repeat_interleave(group, 1).float()
    actual = asm_flash_attention(q, k, v, **kwargs)
    error = (expected - actual).abs().max().item()
    assert error <= 3e-3


@pytest.mark.parametrize("dim", (64, 128))
@pytest.mark.parametrize("length,causal", ((128, False), (513, True), (2048, False), (4096, True)))
def test_gfx1201_asm_fa2(gpu, dim, length, causal):
    check_attention(gpu, dim=dim, q_len=length, kv_len=length, heads=4, kv_heads=2, causal=causal)


@pytest.mark.parametrize("tiles", (1, 2, 4))
def test_gfx1201_asm_fa2_masks(gpu, tiles):
    check_attention(gpu, dim=128, q_len=129, kv_len=513, heads=6, kv_heads=2, batch=2,
                    causal=True, causal_offset=392, window_size=57, softcap=0.8,
                    scale=0.11, key_tiles=tiles)


def test_gfx1201_asm_fa2_empty_window(gpu):
    check_attention(gpu, dim=64, q_len=33, kv_len=17, heads=2, kv_heads=1,
                    causal_offset=32, window_size=8, scale=0.2)


def test_gfx1201_public_flash_attention(gpu):
    from pytorch_ext import flash_attention
    from pytorch_ext.gfx12_fa2 import asm_flash_attention

    q = gpu.randn(1, 4, 129, 64, device="cuda", dtype=gpu.bfloat16)
    k = q[:, :2]
    v = gpu.randn_like(k)
    output = flash_attention(q, k, v, causal=True)
    assert output.dtype == q.dtype and output.is_contiguous()
    gpu.testing.assert_close(output, asm_flash_attention(q, k, v, causal=True).bfloat16(),
                             rtol=0, atol=0)


def test_gfx1201_asm_fa2_large_common_logit(gpu):
    from pytorch_ext.gfx12_fa2 import asm_flash_attention

    q = gpu.zeros(1, 1, 32, 64, device="cuda", dtype=gpu.bfloat16)
    k = gpu.zeros(1, 1, 128, 64, device="cuda", dtype=q.dtype)
    rng = gpu.Generator(device="cuda").manual_seed(914)
    v = gpu.randn(k.shape, device="cuda", dtype=q.dtype, generator=rng) * 16
    keys = gpu.randint(-8, 9, (128,), device="cuda", generator=rng) / 8
    q[..., 0] = k[..., 0] = 256
    q[..., 1] = 1
    k[..., 1] = keys

    # QK has a large constant term of 65536. It cancels in softmax.
    expected = keys.softmax(0) @ v[0, 0].float()
    actual = asm_flash_attention(q, k, v, scale=1.0)
    assert (actual - expected).abs().max().item() <= 3e-3
