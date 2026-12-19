"""Numerical checks for RDNA 4 FP8 WMMA, Split-K fusion, and HIP graph replay."""

import pytest

torch = pytest.importorskip("torch")

from pytorch_ext import fused_ops


@pytest.fixture(scope="module", autouse=True)
def gfx1201():
    if not torch.cuda.is_available():
        pytest.skip("requires ROCm with gfx1201")
    if getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    torch.manual_seed(1201)


def _relative_error(actual, ref):
    return torch.linalg.vector_norm(actual.float() - ref) / torch.linalg.vector_norm(ref)


@pytest.mark.parametrize("m", range(1, 17))
def test_wmma(m):
    n, k = 145, 272
    x, w = (torch.randn(rows, k, device="cuda").to(torch.float8_e4m3fn) for rows in (m, n))
    xs, ws = (0.125 + torch.rand(rows, device="cuda") for rows in (m, n))
    ref = (x.float() * xs[:, None]) @ (w.float() * ws[:, None]).T
    for splits in (1, 4):
        actual = fused_ops.fused_fp8_skinny_wmma(x, xs, w, ws, splits)
        assert _relative_error(actual, ref) < 1e-2


def test_wmma_fused_splitk_norm():
    n, k, m = 384, 272, 7
    x, w = (torch.randn(rows, k, device="cuda").to(torch.float8_e4m3fn) for rows in (m, n))
    xs, ws = (torch.full((rows,), 0.125, device="cuda") for rows in (m, n))
    partials = fused_ops.fused_fp8_skinny_wmma(x, xs, w, ws, 4, return_partials=True)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    norm_w = torch.rand(n, device="cuda", dtype=torch.bfloat16)
    ref_sum = residual.float() + (x.float() * xs[:, None]) @ (w.float() * ws[:, None]).T
    reference = ref_sum * ref_sum.square().mean(-1, keepdim=True).add(1e-5).rsqrt() * norm_w
    out, scale = fused_ops.fused_splitk_reduce_add_rmsnorm_fp8_quant(partials, residual, norm_w)
    assert torch.nn.functional.cosine_similarity(
        (out.float() * scale).flatten(), reference.flatten(), dim=0
    ) > 0.998
    assert _relative_error(residual, ref_sum) < 1e-2


@pytest.mark.parametrize("fp8_kv", [False, True])
@torch.inference_mode()
def test_graph_decode(fp8_kv):
    transformers = pytest.importorskip("transformers")
    from amdgpu_arch import optimize

    cfg = transformers.Qwen3Config(vocab_size=1024, hidden_size=256, intermediate_size=512,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
                                   head_dim=64)
    model = transformers.Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    fused = optimize(model, fp8=True, fp8_kv=fp8_kv, max_seq_len=256, device="cuda")
    ids = torch.tensor([[12, 34, 56, 78, 90], [30, 34, 68, 33, 71]], device="cuda")
    ref = fused.generate(ids, max_new_tokens=20, do_sample=False, eos_token_id=[])
    actual = fused.generate(ids, max_new_tokens=20, do_sample=False, eos_token_id=[], use_decode_graph=True)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
