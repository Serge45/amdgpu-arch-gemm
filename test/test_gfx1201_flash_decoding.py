"""Hardware tests for the RDNA 4 contiguous and paged decode paths."""

import math

import pytest

torch = pytest.importorskip("torch")
import pytorch_ext
from pytorch_ext.fused_ops import hip_flash_decode


@pytest.fixture(scope="module", autouse=True)
def gfx1201():
    if not torch.cuda.is_available():
        pytest.skip("requires ROCm with gfx1201")
    if getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    torch.manual_seed(1201)


def _reference(q, k, v, k_scale, v_scale, softcap, scale):
    groups = q.size(1) // k.size(1)
    logits = (q.float() @ k.float().repeat_interleave(groups, 1).transpose(-1, -2)) * (scale * k_scale)
    if softcap:
        logits = softcap * (logits / softcap).tanh()
    return logits.softmax(-1) @ (v.float().repeat_interleave(groups, 1) * v_scale)


def _assert_close(actual, ref, fp8):
    err = (actual.float() - ref).abs().max().item()
    assert err < (2e-2 if fp8 else 3e-3)
    if fp8:
        similarity = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref.flatten(), dim=0)
        assert similarity > 0.998


@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16", "float8_e4m3fn"])
@pytest.mark.parametrize("paged", [False, True])
def test_decode(dim, dtype_name, paged):
    dtype = getattr(torch, dtype_name)
    fp8 = dtype == torch.float8_e4m3fn
    q = torch.randn(2, 8, 1, dim, device="cuda", dtype=torch.float16 if dtype == torch.float16 else torch.bfloat16)
    k, v = (torch.randn(2, 2, 272, dim, device="cuda").to(dtype) for _ in range(2))
    lengths = torch.tensor([263, 141], dtype=torch.int32, device="cuda")
    window, scale, softcap = 105, 1.2 / math.sqrt(dim), 1.75
    ks, vs = (0.75, 1.25) if fp8 else (1.0, 1.0)
    if paged:
        slots = torch.randperm(34, device="cuda").reshape(2, 17).int()

        def page_pool(x):
            pool = torch.empty((34, 2, 16, dim), dtype=dtype, device="cuda")
            pages = x.reshape(2, 2, 17, 16, dim).transpose(1, 2).reshape(34, 2, 16, dim)
            # Index copy through bytes for OCP tensors.
            pool.view(torch.uint8).index_copy_(0, slots.flatten().long(), pages.view(torch.uint8))
            return pool

        actual = pytorch_ext.flash_decoding_paged(
            q, page_pool(k), page_pool(v), slots, lengths, ks, vs, 7, softcap, scale,
            window_size=window,
        )
    else:
        actual = hip_flash_decode(
            q, k, v, lengths=lengths, num_splits=7, window_size=window,
            k_scale=ks, v_scale=vs, softcap=softcap, scale=scale,
        )
    refs = []
    for b, end in enumerate((263, 141)):
        start = end - window
        refs.append(_reference(q[b:b + 1], k[b:b + 1, :, start:end],
                               v[b:b + 1, :, start:end], ks, vs, softcap, scale))
    _assert_close(actual, torch.cat(refs), fp8)


@pytest.mark.parametrize("splits", [1, 0])
def test_public_contiguous_decode(splits):
    q = torch.randn(1, 16, 1, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, 4, 401, 128, device="cuda", dtype=q.dtype) for _ in range(2))
    # Unaligned sequence slice with a pitch inherited from a longer cache.
    k, v = k[:, :, 1:397], v[:, :, 1:397]
    scale = 1 / math.sqrt(128)
    ref = _reference(q, k, v, 1, 1, 0, scale)
    _assert_close(pytorch_ext.flash_decoding(q, k, v, num_splits=splits), ref, False)
    k8, v8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
    ref = _reference(q, k8, v8, 0.5, 2, 0, scale)
    actual = pytorch_ext.flash_decoding_fp8_kv(q, k8, v8, 0.5, 2, num_splits=splits)
    _assert_close(actual, ref, True)
