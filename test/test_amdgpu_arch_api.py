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

    class _FakeTensor(torch.Tensor):
        pass

    q = torch.randn(1, 32, 16, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)

    with mock.patch("amdgpu_arch.integrations.is_gfx942_device", return_value=True):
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
