"""HuggingFace-compatible Llama wrapper and one-line `optimize()` entrypoint."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from amdgpu_arch.integrations import detect_device_target, register_transformers_attention


class _FusedCache:
    """Lightweight static KV cache compatible with OptimizedLlamaForCausalLM."""

    def __init__(
        self,
        k_caches: List[Any],
        v_caches: List[Any],
        max_len: int,
        fp8_kv: bool = False,
        k_scales: Optional[List[float]] = None,
        v_scales: Optional[List[float]] = None,
    ) -> None:
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.max_len = max_len
        self.seq_len = 0
        self.seq_lens: Optional[List[int]] = None
        self.fp8_kv = fp8_kv
        self.k_scales = k_scales
        self.v_scales = v_scales

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self.seq_len

    def get_max_cache_shape(self) -> int:
        return self.max_len

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            self.seq_len = max(0, self.seq_len + max_length)
        else:
            self.seq_len = min(self.seq_len, max_length)

    def __len__(self) -> int:
        return len(self.k_caches)


if torch is not None and nn is not None:

    class OptimizedLlamaForCausalLM(nn.Module):
        """Drop-in HuggingFace-compatible wrapper backed by FusedLlamaModel."""

        def __init__(
            self,
            hf_model: nn.Module,
            fp8: bool = False,
            fp8_kv: bool = False,
            max_seq_len: int = 16384,
            device: Optional[torch.device] = None,
        ) -> None:
            super().__init__()
            from pytorch_ext.llama_fused import FusedLlamaModel

            self.config = hf_model.config
            self.generation_config = getattr(hf_model, "generation_config", None)
            first_param = next(hf_model.parameters())
            self._device = first_param.device if device is None else torch.device(device)
            self._dtype = first_param.dtype
            self.fp8 = fp8
            self.fp8_kv = fp8_kv
            self.max_seq_len = max_seq_len
            self._fused = FusedLlamaModel.from_hf(
                hf_model, max_seq_len=max_seq_len, fp8_weights=fp8, device=self._device
            )

        @property
        def device(self) -> torch.device:
            return self._device

        @property
        def dtype(self) -> torch.dtype:
            return self._dtype

        def alloc_cache(self, batch: int, max_len: Optional[int] = None) -> _FusedCache:
            cap = int(max_len if max_len is not None else self.max_seq_len)
            kv_dt = (
                getattr(torch, self._fused.fp8_dtype_name)
                if self.fp8_kv
                else torch.bfloat16
            )
            k_caches, v_caches = self._fused.alloc_kv_caches(
                batch, cap, dtype=kv_dt, device=self._device
            )
            return _FusedCache(k_caches, v_caches, cap, fp8_kv=self.fp8_kv)

        def forward(
            self,
            input_ids: torch.Tensor,
            past_key_values: Optional[_FusedCache] = None,
            use_cache: bool = True,
            attention_mask: Optional[torch.Tensor] = None,
            last_token_only: bool = False,
            **kwargs: Any,
        ):
            batch, seq_q = input_ids.shape
            cache = past_key_values
            if cache is None:
                cache = self.alloc_cache(batch, max_len=max(self.max_seq_len, seq_q + 256))
            has_left_pad = (
                attention_mask is not None
                and seq_q > 1
                and cache.seq_len == 0
                and bool((attention_mask[:, :seq_q] == 0).any().item())
            )
            if has_left_pad:
                valid_lens: List[int] = []
                out_chunks: List[Optional[torch.Tensor]] = []
                logits_full: Optional[torch.Tensor] = None
                for b in range(batch):
                    vlen = int(attention_mask[b, :seq_q].sum().item())
                    vlen = max(1, min(seq_q, vlen))
                    valid_lens.append(vlen)
                    pad_b = seq_q - vlen
                    k_b = [kc[b : b + 1] for kc in cache.k_caches]
                    v_b = [vc[b : b + 1] for vc in cache.v_caches]
                    lb = self._fused.forward_step(
                        input_ids[b : b + 1, pad_b:],
                        k_b,
                        v_b,
                        pos_offset=0,
                        seq_kv_len=vlen,
                        k_scales=cache.k_scales,
                        v_scales=cache.v_scales,
                        last_token_only=last_token_only,
                    )
                    if logits_full is None:
                        out_seq = 1 if last_token_only else seq_q
                        logits_full = torch.zeros(
                            (batch, out_seq, lb.shape[-1]),
                            device=lb.device,
                            dtype=lb.dtype,
                        )
                    if last_token_only:
                        logits_full[b : b + 1].copy_(lb)
                    else:
                        logits_full[b : b + 1, pad_b:].copy_(lb)
                logits = logits_full
                cache.seq_lens = valid_lens
                cache.seq_len = max(valid_lens)
            elif seq_q == 1 and cache.seq_lens is not None:
                logits = self._fused.forward_step(
                    input_ids,
                    cache.k_caches,
                    cache.v_caches,
                    pos_offset=0,
                    seq_kv_len=0,
                    k_scales=cache.k_scales,
                    v_scales=cache.v_scales,
                    seq_lens=cache.seq_lens,
                )
                cache.seq_lens = [s + 1 for s in cache.seq_lens]
                cache.seq_len = max(cache.seq_lens)
            else:
                pos_offset = cache.seq_len
                seq_kv_len = pos_offset + seq_q
                logits = self._fused.forward_step(
                    input_ids,
                    cache.k_caches,
                    cache.v_caches,
                    pos_offset=pos_offset,
                    seq_kv_len=seq_kv_len,
                    k_scales=cache.k_scales,
                    v_scales=cache.v_scales,
                    last_token_only=last_token_only,
                )
                cache.seq_len = seq_kv_len
            try:
                from transformers.modeling_outputs import CausalLMOutputWithPast

                return CausalLMOutputWithPast(
                    logits=logits,
                    past_key_values=cache if use_cache else None,
                )
            except ImportError:
                return logits, cache

        def _capture_decode_step(self, token: torch.Tensor, cache: _FusedCache):
            """Capture one HIP decode step with a mutable device-side cache length."""
            if not self._fused.has_hip_fd or cache.seq_lens is not None:
                raise ValueError("HIP graphs require uniform sequence lengths and HIP FlashDecoding")
            if not 0 < cache.seq_len < cache.max_len:
                raise ValueError("HIP graph capture requires a partially filled KV cache")

            device = token.device
            static_token = token.clone()
            length = torch.full((1,), cache.seq_len + 1, dtype=torch.int32, device=device)
            stream = torch.cuda.Stream(device=device)
            current = torch.cuda.current_stream(device)
            stream.wait_stream(current)

            def step():
                return self._fused.forward_step(
                    static_token, cache.k_caches, cache.v_caches, pos_offset=0,
                    seq_kv_len=cache.max_len, k_scales=cache.k_scales, v_scales=cache.v_scales,
                    decode_length=length,
                )

            with torch.cuda.stream(stream):
                # Warm up library dispatch and allocations at the first decode position.
                for _ in range(2):
                    step()
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                logits = step()

            queued_replays = 0

            def replay(next_token):
                nonlocal queued_replays
                if cache.seq_len >= cache.max_len:
                    raise ValueError("HIP graph KV cache capacity exceeded")
                if queued_replays == 8:
                    # Bound the number of outstanding HIP graph submissions.
                    torch.cuda.current_stream(device).synchronize()
                    queued_replays = 0
                static_token.copy_(next_token)
                length.fill_(cache.seq_len + 1)
                graph.replay()
                queued_replays += 1
                cache.seq_len += 1
                return logits

            return replay

        @torch.inference_mode()
        def generate(
            self,
            input_ids: Optional[torch.Tensor] = None,
            max_new_tokens: int = 64,
            do_sample: bool = False,
            temperature: float = 1.0,
            top_p: float = 1.0,
            eos_token_id: Optional[int | List[int] | Tuple[int, ...]] = None,
            use_decode_graph: bool = False,
            **kwargs: Any,
        ) -> torch.Tensor:
            if input_ids is None:
                raise ValueError("input_ids is required for OptimizedLlamaForCausalLM.generate()")
            batch, prompt_len = input_ids.shape
            if use_decode_graph and not self._fused.has_hip_fd:
                raise ValueError("use_decode_graph requires HIP FlashDecoding")
            if eos_token_id is None and self.config is not None:
                eos_token_id = getattr(self.config, "eos_token_id", None)
            eos_ids: set[int] = set()
            if isinstance(eos_token_id, int):
                eos_ids.add(eos_token_id)
            elif isinstance(eos_token_id, (list, tuple)):
                eos_ids.update(int(x) for x in eos_token_id)

            cache = self.alloc_cache(batch, max_len=prompt_len + max_new_tokens + 16)
            attention_mask = kwargs.get("attention_mask", None)
            out = self.forward(
                input_ids,
                past_key_values=cache,
                use_cache=True,
                attention_mask=attention_mask,
                last_token_only=True,
            )
            logits = out.logits if hasattr(out, "logits") else out[0]

            def _sample_next(step_logits: torch.Tensor) -> torch.Tensor:
                last = step_logits[:, -1, :]
                if not do_sample or temperature <= 0.0:
                    return last.argmax(dim=-1, keepdim=True)
                probs = torch.softmax(last.float() / float(temperature), dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    remove = cum_probs - sorted_probs > top_p
                    sorted_probs[remove] = 0.0
                    sorted_probs.div_(sorted_probs.sum(dim=-1, keepdim=True))
                    picked = torch.multinomial(sorted_probs, num_samples=1)
                    return sorted_idx.gather(-1, picked)
                return torch.multinomial(probs, num_samples=1)

            tokens = [input_ids]
            next_tok = _sample_next(logits)
            tokens.append(next_tok)

            if max_new_tokens > 1:
                replay = None
                finished = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
                if eos_ids:
                    for eid in eos_ids:
                        finished |= next_tok.squeeze(-1) == eid
                for _ in range(max_new_tokens - 1):
                    if eos_ids and bool(finished.all().item()):
                        break
                    if use_decode_graph:
                        if replay is None:
                            replay = self._capture_decode_step(next_tok, cache)
                        logits = replay(next_tok)
                    else:
                        out = self.forward(next_tok, past_key_values=cache, use_cache=True)
                        logits = out.logits if hasattr(out, "logits") else out[0]
                    next_tok = _sample_next(logits)
                    tokens.append(next_tok)
                    if eos_ids:
                        for eid in eos_ids:
                            finished |= next_tok.squeeze(-1) == eid
            return torch.cat(tokens, dim=-1)


def _is_supported_decoder_hf(model: Any, check_device: bool = True) -> bool:
    if torch is None or not hasattr(model, "model") or not hasattr(model, "lm_head"):
        return False
    inner = model.model
    if not (hasattr(inner, "layers") and hasattr(inner, "embed_tokens") and hasattr(inner, "norm")):
        return False
    if len(inner.layers) == 0:
        return False
    cfg = getattr(model, "config", None)
    if cfg is not None:
        model_type = str(getattr(cfg, "model_type", "")).lower()
        if model_type in ("gemma",):
            return False
        hidden_act = getattr(cfg, "hidden_act", None)
        if hidden_act is not None and str(hidden_act).lower() not in (
            "silu",
            "gelu_pytorch_tanh",
            "gelu_new",
            "gelu",
        ):
            return False
        hidden_size = getattr(cfg, "hidden_size", None)
        num_hq = getattr(cfg, "num_attention_heads", None)
        cfg_hd = getattr(cfg, "head_dim", None)
        head_dim = int(cfg_hd) if cfg_hd is not None else (
            int(hidden_size) // int(num_hq) if (hidden_size and num_hq) else 0
        )
        if head_dim not in (64, 128, 256):
            return False
        if hidden_size is not None and int(hidden_size) % 8 != 0:
            return False
        inter_size = getattr(cfg, "intermediate_size", None)
        if inter_size is not None and (2 * int(inter_size)) % 16 != 0:
            return False
    layer0 = inner.layers[0]
    if not (hasattr(layer0, "self_attn") and hasattr(layer0, "mlp")):
        return False
    attn0 = layer0.self_attn
    if not (hasattr(attn0, "q_proj") and hasattr(attn0, "k_proj") and hasattr(attn0, "v_proj") and hasattr(attn0, "o_proj")):
        return False
    if getattr(attn0.o_proj, "bias", None) is not None:
        return False
    if getattr(inner, "rotary_emb", None) is None and getattr(attn0, "rotary_emb", None) is None:
        return False
    mlp0 = layer0.mlp
    if not (hasattr(mlp0, "gate_proj") and hasattr(mlp0, "up_proj") and hasattr(mlp0, "down_proj")):
        return False
    for proj in (mlp0.gate_proj, mlp0.up_proj, mlp0.down_proj):
        if getattr(proj, "bias", None) is not None:
            return False
    if not check_device:
        return True
    try:
        param = next(model.parameters())
    except StopIteration:
        return False
    return param.is_cuda and param.dtype == torch.bfloat16 and detect_device_target(param.device) is not None


def _is_supported_llama_hf(model: Any) -> bool:
    return _is_supported_decoder_hf(model, check_device=True)


def optimize(
    model: Any,
    fp8: bool = False,
    fp8_kv: bool = False,
    max_seq_len: int = 16384,
    *,
    device: Any = None,
) -> Any:
    """
    Inference optimizer for HuggingFace models on supported AMD GPUs.

    For BF16 Llama, Qwen2/Qwen2.5, Qwen3 Dense, Mistral, and Gemma-2/Gemma-3 Dense CausalLMs on gfx942,
    replaces the model with `OptimizedLlamaForCausalLM` (full RMSNorm/QKV+Bias/
    QK-Norm+RoPE+KV/SwiGLU+GeGLU/Skinny-MFMA fusion).
    Pass `device="cuda"` with a CPU BF16 model and `fp8=True` to pack weights
    on the CPU before transferring them to the GPU.

    For all other models or devices, safely registers and enables `attn_implementation="amdgpu_arch"`
    with automatic fallback to PyTorch SDPA.
    """
    if device is not None:
        if not fp8 or not _is_supported_decoder_hf(model, check_device=False):
            raise ValueError("device requires a supported decoder model and fp8=True")
        param = next(model.parameters())
        if param.dtype != torch.bfloat16 or detect_device_target(device) is None:
            raise ValueError("device requires BF16 weights and a supported ROCm destination")
        if isinstance(device, int):
            device = torch.device("cuda", device)
        return OptimizedLlamaForCausalLM(
            model, fp8=fp8, fp8_kv=fp8_kv, max_seq_len=max_seq_len, device=device
        )
    if _is_supported_decoder_hf(model):
        return OptimizedLlamaForCausalLM(
            model, fp8=fp8, fp8_kv=fp8_kv, max_seq_len=max_seq_len
        )
    register_transformers_attention("amdgpu_arch")
    if hasattr(model, "config"):
        try:
            model.config._attn_implementation = "amdgpu_arch"
        except Exception:
            pass
    return model
