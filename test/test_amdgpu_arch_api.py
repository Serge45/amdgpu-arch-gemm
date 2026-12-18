"""Unit tests for the drop-in `amdgpu_arch` release package & fallback logic."""

from __future__ import annotations

import math
import sys
import types
from unittest import mock

import pytest

import amdgpu_arch
from amdgpu_arch.doctor import run_doctor
from amdgpu_arch.integrations import (
    _is_zero_decode_mask,
    can_use_amdgpu_arch_sdpa,
    register_transformers_attention,
    sdpa_kernel,
)


def test_public_exports_and_doctor_no_crash() -> None:
    assert hasattr(amdgpu_arch, "optimize")
    assert hasattr(amdgpu_arch, "sdpa_kernel")
    assert hasattr(amdgpu_arch, "register_transformers_attention")
    assert hasattr(amdgpu_arch, "can_use_amdgpu_arch_sdpa")
    rc = run_doctor(run_kernel_check=False)
    assert rc in (0, 1)


def test_sdpa_fallback_and_context_manager() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    orig_sdpa = F.scaled_dot_product_attention
    q = torch.randn(1, 4, 8, 64)
    k = torch.randn(1, 4, 8, 64)
    v = torch.randn(1, 4, 8, 64)

    # CPU tensor must fall back cleanly
    assert can_use_amdgpu_arch_sdpa(q, k, v) is False
    with sdpa_kernel():
        assert F.scaled_dot_product_attention is not orig_sdpa
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert out.shape == q.shape
    assert F.scaled_dot_product_attention is orig_sdpa

    # Exception safety inside sdpa_kernel()
    with pytest.raises(RuntimeError):
        with sdpa_kernel():
            raise RuntimeError("boom")
    assert F.scaled_dot_product_attention is orig_sdpa


def test_can_use_sdpa_mocked_gfx942() -> None:
    torch = pytest.importorskip("torch")

    from generator.target_spec import GFX942

    q = torch.randn(1, 32, 16, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)

    with mock.patch("amdgpu_arch.integrations.detect_device_target", return_value=GFX942):
        with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            assert can_use_amdgpu_arch_sdpa(q, k, v, is_causal=True) is True
            # Custom attn_mask -> fallback
            assert can_use_amdgpu_arch_sdpa(q, k, v, attn_mask=torch.zeros(1, 1, 16, 16)) is False
            # Dropout -> fallback
            assert can_use_amdgpu_arch_sdpa(q, k, v, dropout_p=0.1) is False
            # Training mode -> fallback
            q_grad = q.clone().float().requires_grad_(True)
            assert can_use_amdgpu_arch_sdpa(q_grad, k.float(), v.float()) is False
            # Non-standard scale -> fallback
            assert can_use_amdgpu_arch_sdpa(q, k, v, scale=0.5) is False
            assert can_use_amdgpu_arch_sdpa(q, k, v, scale=1.0 / math.sqrt(128)) is True
            # Unsupported head_dim -> fallback
            q96 = torch.randn(1, 32, 16, 96, dtype=torch.bfloat16)
            k96 = torch.randn(1, 8, 16, 96, dtype=torch.bfloat16)
            v96 = torch.randn(1, 8, 16, 96, dtype=torch.bfloat16)
            assert can_use_amdgpu_arch_sdpa(q96, k96, v96) is False


def test_zero_decode_mask_and_transformers_registration() -> None:
    torch = pytest.importorskip("torch")
    assert _is_zero_decode_mask(None, 4) is True
    assert _is_zero_decode_mask(torch.zeros(1, 1, 1, 8), 1) is True
    assert _is_zero_decode_mask(torch.ones(1, 1, 1, 8, dtype=torch.bool), 1) is True
    assert _is_zero_decode_mask(torch.tensor([[[[0.0, -1e9]]]]), 1) is False
    assert _is_zero_decode_mask(torch.zeros(1, 1, 4, 8), 4) is False

    # Mock transformers ALL_ATTENTION_FUNCTIONS and sdpa_attention_forward
    fake_reg = {}

    class _FakeMap(dict):
        def register(self, key, fn):
            self[key] = fn

    fake_mod_utils = types.ModuleType("transformers.modeling_utils")
    fake_mod_utils.ALL_ATTENTION_FUNCTIONS = _FakeMap()  # type: ignore[attr-defined]
    fake_sdpa_mod = types.ModuleType("transformers.integrations.sdpa_attention")
    fake_sdpa_mod.sdpa_attention_forward = lambda *a, **kw: ("fallback", None)  # type: ignore[attr-defined]
    fake_tf = types.ModuleType("transformers")
    fake_int = types.ModuleType("transformers.integrations")

    with mock.patch.dict(
        sys.modules,
        {
            "transformers": fake_tf,
            "transformers.modeling_utils": fake_mod_utils,
            "transformers.integrations": fake_int,
            "transformers.integrations.sdpa_attention": fake_sdpa_mod,
        },
    ):
        assert register_transformers_attention("test_amdgpu_arch") is True
        fn = fake_mod_utils.ALL_ATTENTION_FUNCTIONS["test_amdgpu_arch"]
        q = torch.randn(1, 4, 8, 64)
        k = torch.randn(1, 4, 8, 64)
        v = torch.randn(1, 4, 8, 64)
        # CPU falls back to sdpa_attention_forward
        res, _ = fn(types.SimpleNamespace(is_causal=True), q, k, v, None)
        assert res == "fallback"


def test_optimize_cpu_fallback() -> None:
    torch = pytest.importorskip("torch")
    dummy = torch.nn.Linear(8, 8)
    dummy.config = types.SimpleNamespace(_attn_implementation="sdpa")  # type: ignore[attr-defined]
    out = amdgpu_arch.optimize(dummy)
    assert out is dummy


def _make_fake_decoder(
    model_type: str = "llama",
    hidden_size: int = 512,
    num_heads: int = 8,
    head_dim: int | None = None,
    inter_size: int = 1024,
    qkv_bias: bool = False,
    o_bias: bool = False,
    qk_norm: bool = False,
    hidden_act: str = "silu",
    moe: bool = False,
):
    import torch

    eff_hd = head_dim if head_dim is not None else hidden_size // num_heads
    attn = types.SimpleNamespace(
        q_proj=torch.nn.Linear(hidden_size, num_heads * eff_hd, bias=qkv_bias),
        k_proj=torch.nn.Linear(hidden_size, num_heads * eff_hd, bias=qkv_bias),
        v_proj=torch.nn.Linear(hidden_size, num_heads * eff_hd, bias=qkv_bias),
        o_proj=torch.nn.Linear(num_heads * eff_hd, hidden_size, bias=o_bias),
    )
    if qk_norm:
        attn.q_norm = types.SimpleNamespace(weight=torch.nn.Parameter(torch.ones(eff_hd)))
        attn.k_norm = types.SimpleNamespace(weight=torch.nn.Parameter(torch.ones(eff_hd)))
    if moe:
        mlp = types.SimpleNamespace(gate=torch.nn.Linear(hidden_size, 8, bias=False), experts=[])
    else:
        mlp = types.SimpleNamespace(
            gate_proj=torch.nn.Linear(hidden_size, inter_size, bias=False),
            up_proj=torch.nn.Linear(hidden_size, inter_size, bias=False),
            down_proj=torch.nn.Linear(inter_size, hidden_size, bias=False),
        )
    layer0 = types.SimpleNamespace(self_attn=attn, mlp=mlp)
    inner = types.SimpleNamespace(
        layers=[layer0],
        embed_tokens=torch.nn.Embedding(32, hidden_size),
        norm=types.SimpleNamespace(weight=torch.nn.Parameter(torch.ones(hidden_size))),
        rotary_emb=object(),
    )
    cfg = types.SimpleNamespace(
        model_type=model_type,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        head_dim=eff_hd,
        intermediate_size=inter_size,
        hidden_act=hidden_act,
    )
    return types.SimpleNamespace(model=inner, lm_head=object(), config=cfg)


def test_supported_decoder_detection_and_sliding_window() -> None:
    pytest.importorskip("torch")
    from amdgpu_arch.hf_wrapper import _is_supported_decoder_hf
    from pytorch_ext.llama_fused import _get_layer_sliding_window

    assert _is_supported_decoder_hf(_make_fake_decoder("llama"), check_device=False) is True
    assert _is_supported_decoder_hf(_make_fake_decoder("qwen2", qkv_bias=True), check_device=False) is True
    assert _is_supported_decoder_hf(_make_fake_decoder("qwen3", hidden_size=512, num_heads=8, head_dim=128, qk_norm=True), check_device=False) is True
    assert _is_supported_decoder_hf(_make_fake_decoder("mistral"), check_device=False) is True
    assert _is_supported_decoder_hf(_make_fake_decoder("gemma2", hidden_size=512, num_heads=2, head_dim=256, hidden_act="gelu_pytorch_tanh"), check_device=False) is True
    assert _is_supported_decoder_hf(_make_fake_decoder("gemma3_text", hidden_size=512, num_heads=2, head_dim=256, qk_norm=True, hidden_act="gelu_pytorch_tanh"), check_device=False) is True

    # Unsupported variants must fall back cleanly
    assert _is_supported_decoder_hf(_make_fake_decoder("gemma", hidden_act="gelu_pytorch_tanh"), check_device=False) is False
    assert _is_supported_decoder_hf(_make_fake_decoder("qwen3_moe", moe=True), check_device=False) is False
    assert _is_supported_decoder_hf(_make_fake_decoder("llama", o_bias=True), check_device=False) is False
    assert _is_supported_decoder_hf(_make_fake_decoder("llama", head_dim=512), check_device=False) is False

    # Sliding window config semantics
    qwen_cfg_off = types.SimpleNamespace(model_type="qwen2", sliding_window=4096, use_sliding_window=False, max_window_layers=28)
    assert _get_layer_sliding_window(qwen_cfg_off, 30) == 0
    qwen_cfg_on = types.SimpleNamespace(model_type="qwen2", sliding_window=4096, use_sliding_window=True, max_window_layers=20)
    assert _get_layer_sliding_window(qwen_cfg_on, 19) == 0
    assert _get_layer_sliding_window(qwen_cfg_on, 20) == 4096
    mistral_cfg = types.SimpleNamespace(model_type="mistral", sliding_window=4096)
    assert _get_layer_sliding_window(mistral_cfg, 0) == 4096


def test_target_spec_and_device_detection() -> None:
    from amdgpu_arch import detect_device_target
    from generator.target_spec import get_target_spec

    s942 = get_target_spec("gfx942")
    assert s942 is not None
    assert s942.name == "gfx942"
    assert s942.wavefront_size == 64
    assert s942.fp8_format == "fnuz"
    assert s942.fp8_max == 240.0
    assert s942.torch_fp8_dtype_name == "float8_e4m3fnuz"
    assert s942.has_asm_fa2 is True
    assert s942.has_asm_fd is True
    assert s942.has_skinny_fp8_mfma is True

    # Suffix stripping
    assert get_target_spec("gfx942:sramecc+:xnack-") == s942

    s1201 = get_target_spec("gfx1201")
    assert s1201 is not None
    assert s1201.name == "gfx1201"
    assert s1201.wavefront_size == 32
    assert s1201.fp8_format == "ocp"
    assert s1201.fp8_max == 448.0
    assert s1201.torch_fp8_dtype_name == "float8_e4m3fn"
    assert s1201.has_asm_fa2 is False
    assert s1201.has_asm_fd is False
    assert s1201.has_skinny_fp8_mfma is False

    s950 = get_target_spec("gfx950")
    assert s950 is not None
    assert s950.wavefront_size == 64
    assert s950.fp8_format == "ocp"
    assert s950.fp8_max == 448.0

    assert get_target_spec("unknown_arch") is None

    torch = pytest.importorskip("torch")
    assert detect_device_target(torch.device("cpu")) is None
