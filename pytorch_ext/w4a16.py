"""Load AWQ GEMM safetensors into the RDNA 4 W4A16 linear implementation."""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path

import torch
from torch import nn

from pytorch_ext.fused_ops import _ensure_fused_loaded


class AWQLinear(nn.Module):
    """Inference linear with repacked INT4 weights and FP16 group scales."""

    def __init__(self, qweight, qzeros, scales, bias=None):
        super().__init__()
        _require_rdna4(qweight.device)
        with torch.cuda.device(qweight.device):
            _ensure_fused_loaded()
            packed, zeros, row_scales = torch.ops.amdgpu_arch_fused.pack_awq(qweight, qzeros, scales)
        self.register_buffer("packed_weight", packed, persistent=False)
        self.register_buffer("group_zeros", zeros, persistent=False)
        self.register_buffer("group_scales", row_scales, persistent=False)
        self.register_parameter("bias", None if bias is None else nn.Parameter(bias, requires_grad=False))

    def forward(self, x):
        return torch.ops.amdgpu_arch_fused.w4a16(
            x, self.packed_weight, self.group_zeros, self.group_scales, self.bias
        )


def _require_rdna4(device):
    from amdgpu_arch.integrations import detect_device_target

    spec = detect_device_target(device)
    if spec is None or spec.name not in ("gfx1200", "gfx1201"):
        raise ValueError("W4A16 requires an RDNA 4 GPU")


def load_awq_model(model_path, *, device="cuda", dtype=torch.bfloat16):
    """Load a local or Hugging Face AWQ GEMM checkpoint on RDNA 4."""
    from accelerate import init_empty_weights
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    device = torch.device(device)
    _require_rdna4(device)
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("W4A16 model dtype must be BF16 or FP16")

    root = Path(model_path)
    if not root.is_dir():
        root = Path(snapshot_download(
            str(model_path), allow_patterns=["*.safetensors", "*.json", "merges.txt", "*.jinja"]
        ))
    cfg = AutoConfig.from_pretrained(root)
    quant = getattr(cfg, "quantization_config", {})
    if (quant.get("quant_method") != "awq" or quant.get("bits") != 4 or
            quant.get("version", "gemm").lower() != "gemm" or not quant.get("zero_point")):
        raise ValueError("expected an asymmetric 4-bit AWQ GEMM checkpoint")
    del cfg.quantization_config
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa", dtype=dtype)

    index = root / "model.safetensors.index.json"
    with torch.cuda.device(device), torch.no_grad(), ExitStack() as stack:
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            shards = {name: stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
                      for name in set(weight_map.values())}
        else:
            name = "model.safetensors"
            shards = {name: stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))}
            weight_map = dict.fromkeys(shards[name].keys(), name)

        def read(name):
            return shards[weight_map[name]].get_tensor(name)

        consumed = set()
        for name in weight_map:
            if not name.endswith(".qweight"):
                continue
            path = name.removesuffix(".qweight")
            module = model.get_submodule(path)
            if not isinstance(module, nn.Linear):
                raise ValueError(f"AWQ weight does not reference a linear module: {path}")
            zeros, scale = path + ".qzeros", path + ".scales"
            params = (read(name).to(device), read(zeros).to(device),
                      read(scale).to(device=device, dtype=torch.float16))
            awq_linear = AWQLinear(*params, bias=module.bias)
            model.set_submodule(path, awq_linear)
            consumed.update((name, zeros, scale))
            del params

        if not consumed:
            raise ValueError("AWQ checkpoint contains no quantized linear weights")
        state = {name: read(name).to(device=device, dtype=dtype) for name in weight_map.keys() - consumed}
        if getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, strict=True, assign=True)
        model.tie_weights()
        # Move non-persistent positional buffers created by the Hugging Face model.
        model.to(device=device)
    if (root / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(root)
    return model.eval()
