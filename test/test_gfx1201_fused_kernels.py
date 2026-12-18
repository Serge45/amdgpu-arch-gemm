"""Numerical tests for Wave32/OCP kernels, run on a ROCm gfx1201 GPU."""

import pytest

torch = pytest.importorskip("torch")

from pytorch_ext import fused_ops as ops


@pytest.fixture(scope="module", autouse=True)
def gfx1201():
    if not torch.cuda.is_available():
        pytest.skip("requires a gfx1201 GPU")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if arch.split(":")[0] != "gfx1201":
        pytest.skip("requires a gfx1201 GPU")
    torch.manual_seed(1201)
    ops._ensure_fused_loaded()


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def rms(x, w, offset=0.0):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * (w.float() + offset)


def check(actual, expected, *, fp8=False):
    actual, expected = actual.float(), expected.float()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert cosine > (0.995 if fp8 else 0.9999)
    if not fp8:
        assert (actual - expected).abs().max() < 2e-2


def check_quant(actual, expected):
    data, scale = actual
    assert data.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(scale, expected.abs().amax(-1, keepdim=True).clamp_min(448e-6) / 448,
                               rtol=1e-4, atol=1e-6)
    check(data.float() * scale, expected, fp8=True)


@pytest.mark.parametrize("hidden", [3072, 4608])
def test_norm_and_quant(hidden):
    x, residual, w = rand(3, hidden), rand(3, hidden), rand(hidden) * 0.125
    check(ops.fused_rmsnorm(x, w, weight_offset=1.0), rms(x.float(), w, 1).bfloat16())
    check_quant(ops.fused_dynamic_fp8_quant(x), x.float())
    check_quant(ops.fused_rmsnorm_fp8_quant(x, w, weight_offset=1.0), rms(x.float(), w, 1))

    summed = x.float() + residual.float()
    rounded = summed.bfloat16()
    rstd = torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-5)
    work = residual.clone()
    check(ops.fused_add_rmsnorm(x, work, w), (rounded.float() * rstd * w.float()).bfloat16())
    torch.testing.assert_close(work, rounded, rtol=0, atol=0)
    work = residual.clone()
    source = summed if hidden <= 4096 else rounded.float()
    check_quant(ops.fused_add_rmsnorm_fp8_quant(x, work, w), source * rstd * w.float())
    torch.testing.assert_close(work, rounded, rtol=0, atol=0)


@pytest.mark.parametrize("inter", [3072, 16384])
@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
def test_activation(activation, inter):
    gu = rand(3, 2 * inter) * 0.5
    gate, up = gu.float().chunk(2, dim=-1)
    activated = (torch.nn.functional.silu(gate) if activation == "swiglu"
                 else torch.nn.functional.gelu(gate, approximate="tanh"))
    expected = activated * up
    check(getattr(ops, f"fused_{activation}")(gu), expected.bfloat16())
    check_quant(getattr(ops, f"fused_{activation}_fp8_quant")(gu), expected)


@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("norm", ["none", "q", "k", "both"])
@pytest.mark.parametrize("fp8", [False, True])
def test_rope_kv_write(dim, norm, fp8):
    # 7 heads exercise both a mixed Q/K iteration and a padded tail.
    nq, nk, seq, pos = 5, 2, 3, 2
    qkv = rand(2, seq, (nq + 2 * nk) * dim) * 0.5
    bias = rand(qkv.size(-1)) * 0.125
    qw = rand(dim) * 0.125 if norm in ("q", "both") else None
    kw = rand(dim) * 0.125 if norm in ("k", "both") else None
    angles = rand(8, dim // 2).float().repeat(1, 2)
    cos, sin = angles.cos(), angles.sin()
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    k_cache, v_cache = [torch.zeros((2, nk, 8, dim), device="cuda", dtype=dtype) for _ in range(2)]
    ks, vs = 0.01, 0.02
    q_out = ops.fused_rope_kv_write(qkv, cos, sin, k_cache, v_cache, pos, nq, nk, dim,
                                    ks, vs, bias, qw, kw, 1e-5, 1.0)
    q, k, v = (qkv.float() + bias.float()).view(2, seq, -1, dim).split([nq, nk, nk], dim=2)

    def rotate(x, weight):
        if weight is not None:
            x = rms(x, weight, 1.0)
        left, right = x.chunk(2, dim=-1)
        return x * cos[None, pos:pos + seq, None] + torch.cat(
            [-right, left], dim=-1
        ) * sin[None, pos:pos + seq, None]

    check(q_out, rotate(q, qw).transpose(1, 2).bfloat16())
    for cache, expected, scale in ((k_cache, rotate(k, kw), ks), (v_cache, v, vs)):
        data = cache[:, :, pos:pos + seq].float()
        expected = expected.transpose(1, 2)
        check(data * scale if fp8 else data, expected if fp8 else expected.bfloat16(), fp8=fp8)
        assert cache[:, :, :pos].float().count_nonzero() == 0
        assert cache[:, :, pos + seq:].float().count_nonzero() == 0


@pytest.mark.parametrize("m", range(1, 9))
def test_fp8_gemv(m):
    x, w = rand(m, 3072) * 0.125, rand(129, 3072).float() * 0.125
    scale = w.abs().amax(-1) / 448
    w8 = (w / scale[:, None]).to(torch.float8_e4m3fn)
    check(ops.fused_fp8_linear_gemv(x, w8, scale), x.float() @ (w8.float() * scale[:, None]).T,
          fp8=True)


def test_bhsd_quant():
    x = rand(2, 32, 3, 128)
    check_quant(ops.fused_bhsd_transpose_fp8_quant(x), x.transpose(1, 2).reshape(6, -1).float())


@pytest.mark.parametrize("hidden", [3072, 4608])
def test_splitk_reduce(hidden):
    parts = torch.randn((4, 2, hidden), device="cuda") * 0.125
    residual, weight = rand(2, hidden), rand(hidden) * 0.125
    summed = residual.float()
    for part in parts:
        summed = summed + part
    rounded = summed.bfloat16()
    source = summed if hidden <= 4096 else rounded.float()
    reference = source * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-5) * weight.float()
    work = residual.clone()
    check(ops.fused_splitk_reduce_add_rmsnorm(parts, work, weight), reference.bfloat16())
    torch.testing.assert_close(work, rounded, rtol=0, atol=0)
    work = residual.clone()
    check_quant(ops.fused_splitk_reduce_add_rmsnorm_fp8_quant(parts, work, weight), reference)
    torch.testing.assert_close(work, rounded, rtol=0, atol=0)


def test_cdna_mfma_ops_are_unavailable():
    x = torch.empty((1, 256), device="cuda", dtype=torch.float8_e4m3fn)
    w = torch.empty((32, 256), device="cuda", dtype=x.dtype)
    scale = torch.ones(1, device="cuda")
    for fn in (ops.fused_fp8_gemm_skinny, ops.fused_fp8_gemm_skinny_2n,
               ops.fused_fp8_gemm_skinny_splitk):
        with pytest.raises(RuntimeError, match="MFMA|not supported"):
            fn(x, scale, w, torch.ones(32, device="cuda"))


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3"])
def test_optimize_cpu_checkpoint(model_type):
    transformers = pytest.importorskip("transformers")
    from amdgpu_arch import optimize

    config = dict(vocab_size=1024, hidden_size=256, intermediate_size=512,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=1)
    if model_type == "qwen2":
        model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**config))
    else:
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(head_dim=64, **config))
    model = model.to(torch.bfloat16).eval()
    ids = torch.tensor([[12, 34, 56, 78, 90, 123]])
    with torch.inference_mode():
        expected = model(ids).logits
        fused = optimize(model, fp8=True, max_seq_len=64, device="cuda")
        actual = fused(ids.cuda()).logits.cpu()
    assert next(model.parameters()).device.type == "cpu"
    assert fused._fused.layers[0].w_qkv.dtype == torch.float8_e4m3fn
    check(actual, expected, fp8=True)


def test_gfx1201_qkv_gemv_dispatch():
    x = rand(1, 1, 4096) * 0.125
    w = rand(6144, 4096)
    scale = w.float().abs().amax(-1) / 448
    w8 = (w.float() / scale[:, None]).to(torch.float8_e4m3fn)
    scale_2d = scale[None, :]
    actual = ops.fused_fp8_linear(x, w8, scale, scale_2d)
    torch.testing.assert_close(actual, ops.fused_fp8_linear_gemv(x, w8, scale), rtol=0, atol=0)

    x8, xs = ops.fused_dynamic_fp8_quant(x.view(1, -1))
    actual = ops.fused_fp8_linear_prequant(x8, xs, w8, scale, scale_2d, (1, 1))
    ref = torch._scaled_mm(x8, w8.T, scale_a=xs, scale_b=scale_2d, out_dtype=torch.bfloat16)
    check(actual.view_as(ref), ref, fp8=True)
