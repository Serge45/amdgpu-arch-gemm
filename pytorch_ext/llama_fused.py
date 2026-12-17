"""Full-fusion BF16 Llama model runner backed by amdgpu_arch FlashAttention/FlashDecoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import pytorch_ext
from pytorch_ext.fused_ops import (
    _ensure_fused_loaded,
    fused_add_rmsnorm,
    fused_add_rmsnorm_fp8_quant,
    fused_bhsd_transpose_fp8_quant,
    fused_fp8_gemm_skinny_splitk,
    fused_fp8_linear,
    fused_fp8_linear_prequant,
    fused_rmsnorm,
    fused_rmsnorm_fp8_quant,
    fused_rope_kv_write,
    fused_splitk_reduce_add_rmsnorm,
    fused_splitk_reduce_add_rmsnorm_fp8_quant,
    fused_swiglu,
    fused_swiglu_fp8_quant,
)


def _quantize_weight_fp8_per_channel(
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_f32 = w.float()
    scale_1d = (w_f32.abs().amax(dim=-1) / 240.0).clamp(min=1e-6).contiguous()
    w_fp8 = (w_f32 / scale_1d.unsqueeze(-1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz).contiguous()
    scale_1xN = scale_1d.view(1, -1).contiguous()
    return w_fp8, scale_1d, scale_1xN


@dataclass
class FusedLlamaLayerWeights:
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_qkv: torch.Tensor
    w_o: torch.Tensor
    w_gate_up: torch.Tensor
    w_down: torch.Tensor
    b_qkv: Optional[torch.Tensor] = None
    q_norm_w: Optional[torch.Tensor] = None
    k_norm_w: Optional[torch.Tensor] = None
    sliding_window: int = 0
    s_qkv_1d: Optional[torch.Tensor] = None
    s_qkv_1xN: Optional[torch.Tensor] = None
    s_o_1d: Optional[torch.Tensor] = None
    s_o_1xN: Optional[torch.Tensor] = None
    s_gu_1d: Optional[torch.Tensor] = None
    s_gu_1xN: Optional[torch.Tensor] = None
    s_down_1d: Optional[torch.Tensor] = None
    s_down_1xN: Optional[torch.Tensor] = None


def _get_layer_sliding_window(cfg: object, layer_idx: int) -> int:
    """Return effective sliding_window (>0) for a transformer layer, or 0 for full attention."""
    sw = getattr(cfg, "sliding_window", None)
    if sw is None or int(sw) <= 0:
        return 0
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is not None and layer_idx < len(layer_types):
        return int(sw) if layer_types[layer_idx] == "sliding_attention" else 0
    model_type = str(getattr(cfg, "model_type", "")).lower()
    if model_type in ("qwen2", "qwen3"):
        if not bool(getattr(cfg, "use_sliding_window", False)):
            return 0
        max_win_layers = int(getattr(cfg, "max_window_layers", 0))
        return int(sw) if layer_idx >= max_win_layers else 0
    return int(sw)


class FusedLlamaModel:
    """Lossless BF16 Llama runner with fused RMSNorm, QKV, RoPE+KV-Write, SwiGLU & FlashDecoding."""

    def __init__(
        self,
        embed_tokens: torch.Tensor,
        lm_head: torch.Tensor,
        final_norm_w: torch.Tensor,
        layers: List[FusedLlamaLayerWeights],
        cos_tab: torch.Tensor,
        sin_tab: torch.Tensor,
        num_heads_q: int,
        num_heads_kv: int,
        head_dim: int,
        rms_eps: float,
        fp8_weights: bool = False,
    ) -> None:
        _ensure_fused_loaded()
        self.embed_tokens = embed_tokens
        self.fp8_weights = fp8_weights
        if fp8_weights and lm_head.dtype == torch.bfloat16:
            lm_fp8, lm_s1d, lm_s1n = _quantize_weight_fp8_per_channel(lm_head)
            self.lm_head = lm_fp8
            self.s_lm_1d: Optional[torch.Tensor] = lm_s1d
            self.s_lm_1xN: Optional[torch.Tensor] = lm_s1n
        else:
            self.lm_head = lm_head
            self.s_lm_1d = None
            self.s_lm_1xN = None
        self.final_norm_w = final_norm_w
        self.layers = layers
        self.cos_tab = cos_tab
        self.sin_tab = sin_tab
        self.num_layers = len(layers)
        self.num_heads_q = num_heads_q
        self.num_heads_kv = num_heads_kv
        self.head_dim = head_dim
        self.rms_eps = rms_eps

    @classmethod
    def from_hf(
        cls,
        hf_model: torch.nn.Module,
        max_seq_len: int = 16384,
        fp8_weights: bool = False,
    ) -> "FusedLlamaModel":
        cfg = hf_model.config
        device = next(hf_model.parameters()).device
        num_heads_q = cfg.num_attention_heads
        num_heads_kv = cfg.num_key_value_heads
        cfg_hd = getattr(cfg, "head_dim", None)
        head_dim = int(cfg_hd) if cfg_hd is not None else (cfg.hidden_size // num_heads_q)
        rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-5))

        layers: List[FusedLlamaLayerWeights] = []
        for idx, layer in enumerate(hf_model.model.layers):
            attn = layer.self_attn
            mlp = layer.mlp
            w_qkv = torch.cat(
                [attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data],
                dim=0,
            ).contiguous()
            qb = getattr(attn.q_proj, "bias", None)
            kb = getattr(attn.k_proj, "bias", None)
            vb = getattr(attn.v_proj, "bias", None)
            b_qkv: Optional[torch.Tensor] = None
            if qb is not None or kb is not None or vb is not None:
                qb_t = qb.data if qb is not None else torch.zeros(num_heads_q * head_dim, device=device, dtype=torch.bfloat16)
                kb_t = kb.data if kb is not None else torch.zeros(num_heads_kv * head_dim, device=device, dtype=torch.bfloat16)
                vb_t = vb.data if vb is not None else torch.zeros(num_heads_kv * head_dim, device=device, dtype=torch.bfloat16)
                b_qkv = torch.cat([qb_t, kb_t, vb_t], dim=0).to(torch.bfloat16).contiguous()
            q_norm_mod = getattr(attn, "q_norm", None)
            k_norm_mod = getattr(attn, "k_norm", None)
            q_norm_w = q_norm_mod.weight.data.to(torch.bfloat16).contiguous() if q_norm_mod is not None else None
            k_norm_w = k_norm_mod.weight.data.to(torch.bfloat16).contiguous() if k_norm_mod is not None else None
            sliding_window = _get_layer_sliding_window(cfg, idx)
            w_gate_up = torch.cat(
                [mlp.gate_proj.weight.data, mlp.up_proj.weight.data],
                dim=0,
            ).contiguous()
            if fp8_weights:
                qkv_w, s_qkv_1d, s_qkv_1xN = _quantize_weight_fp8_per_channel(w_qkv)
                o_w, s_o_1d, s_o_1xN = _quantize_weight_fp8_per_channel(attn.o_proj.weight.data)
                gu_w, s_gu_1d, s_gu_1xN = _quantize_weight_fp8_per_channel(w_gate_up)
                down_w, s_down_1d, s_down_1xN = _quantize_weight_fp8_per_channel(
                    mlp.down_proj.weight.data
                )
                layers.append(
                    FusedLlamaLayerWeights(
                        input_norm_w=layer.input_layernorm.weight.data.contiguous(),
                        post_attn_norm_w=layer.post_attention_layernorm.weight.data.contiguous(),
                        w_qkv=qkv_w,
                        w_o=o_w,
                        w_gate_up=gu_w,
                        w_down=down_w,
                        b_qkv=b_qkv,
                        q_norm_w=q_norm_w,
                        k_norm_w=k_norm_w,
                        sliding_window=sliding_window,
                        s_qkv_1d=s_qkv_1d,
                        s_qkv_1xN=s_qkv_1xN,
                        s_o_1d=s_o_1d,
                        s_o_1xN=s_o_1xN,
                        s_gu_1d=s_gu_1d,
                        s_gu_1xN=s_gu_1xN,
                        s_down_1d=s_down_1d,
                        s_down_1xN=s_down_1xN,
                    )
                )
            else:
                layers.append(
                    FusedLlamaLayerWeights(
                        input_norm_w=layer.input_layernorm.weight.data.contiguous(),
                        post_attn_norm_w=layer.post_attention_layernorm.weight.data.contiguous(),
                        w_qkv=w_qkv,
                        w_o=attn.o_proj.weight.data.contiguous(),
                        w_gate_up=w_gate_up,
                        w_down=mlp.down_proj.weight.data.contiguous(),
                        b_qkv=b_qkv,
                        q_norm_w=q_norm_w,
                        k_norm_w=k_norm_w,
                        sliding_window=sliding_window,
                    )
                )

        rotary_emb = getattr(hf_model.model, "rotary_emb", None)
        if rotary_emb is None:
            rotary_emb = getattr(hf_model.model.layers[0].self_attn, "rotary_emb", None)
        if rotary_emb is None:
            raise ValueError("Could not locate rotary_emb on model or layer 0 self_attn")
        with torch.no_grad():
            dummy = torch.empty((1, max_seq_len, head_dim), device=device, dtype=torch.float32)
            pos_ids = torch.arange(max_seq_len, device=device, dtype=torch.long).unsqueeze(0)
            cos, sin = rotary_emb(dummy, pos_ids)
            cos_tab = cos.squeeze(0).float().contiguous()
            sin_tab = sin.squeeze(0).float().contiguous()

        return cls(
            embed_tokens=hf_model.model.embed_tokens.weight.data.contiguous(),
            lm_head=hf_model.lm_head.weight.data.contiguous(),
            final_norm_w=hf_model.model.norm.weight.data.contiguous(),
            layers=layers,
            cos_tab=cos_tab,
            sin_tab=sin_tab,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            rms_eps=rms_eps,
            fp8_weights=fp8_weights,
        )

    def alloc_kv_caches(
        self,
        batch: int,
        max_len: int,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        dev = device if device is not None else self.embed_tokens.device
        k_caches = [
            torch.empty(
                (batch, self.num_heads_kv, max_len, self.head_dim), device=dev, dtype=dtype
            )
            for _ in range(self.num_layers)
        ]
        v_caches = [
            torch.empty(
                (batch, self.num_heads_kv, max_len, self.head_dim), device=dev, dtype=dtype
            )
            for _ in range(self.num_layers)
        ]
        return k_caches, v_caches

    def forward_step(
        self,
        input_ids: torch.Tensor,
        k_caches: Sequence[torch.Tensor],
        v_caches: Sequence[torch.Tensor],
        pos_offset: int,
        seq_kv_len: int,
        k_scales: Optional[Sequence[float]] = None,
        v_scales: Optional[Sequence[float]] = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        batch, seq_q = input_ids.shape
        residual = F.embedding(input_ids, self.embed_tokens)
        if self.fp8_weights:
            normed_fp8, normed_scale = fused_rmsnorm_fp8_quant(
                residual, self.layers[0].input_norm_w, self.rms_eps
            )
            normed = None
        else:
            normed = fused_rmsnorm(residual, self.layers[0].input_norm_w, self.rms_eps)
            normed_fp8 = None
            normed_scale = None

        is_fp8_kv = k_caches[0].dtype == getattr(torch, "float8_e4m3fnuz", None)
        max_cache_len = k_caches[0].shape[2]

        for idx, lw in enumerate(self.layers):
            k_sc = k_scales[idx] if k_scales is not None else 1.0
            v_sc = v_scales[idx] if v_scales is not None else 1.0

            qkv = (
                fused_fp8_linear_prequant(
                    normed_fp8, normed_scale, lw.w_qkv, lw.s_qkv_1d, lw.s_qkv_1xN, (batch, seq_q)
                )
                if self.fp8_weights
                else F.linear(normed, lw.w_qkv)
            )
            q = fused_rope_kv_write(
                qkv,
                self.cos_tab,
                self.sin_tab,
                k_caches[idx],
                v_caches[idx],
                pos_offset,
                self.num_heads_q,
                self.num_heads_kv,
                self.head_dim,
                k_sc,
                v_sc,
                qkv_bias=lw.b_qkv,
                q_norm_w=lw.q_norm_w,
                k_norm_w=lw.k_norm_w,
                qk_norm_eps=self.rms_eps,
            )

            kv_start = 0
            if seq_q == 1 and lw.sliding_window > 0 and seq_kv_len > lw.sliding_window:
                kv_start = seq_kv_len - lw.sliding_window

            k_in = (
                k_caches[idx]
                if kv_start == 0 and seq_kv_len == max_cache_len
                else k_caches[idx][:, :, kv_start:seq_kv_len, :].contiguous()
            )
            v_in = (
                v_caches[idx]
                if kv_start == 0 and seq_kv_len == max_cache_len
                else v_caches[idx][:, :, kv_start:seq_kv_len, :].contiguous()
            )

            if seq_q == 1:
                if is_fp8_kv:
                    attn_out = pytorch_ext.flash_decoding_fp8_kv(
                        q, k_in, v_in, k_scale=k_sc, v_scale=v_sc
                    )
                else:
                    attn_out = pytorch_ext.flash_decoding(q, k_in, v_in)
                attn_flat = attn_out.view(batch, 1, self.num_heads_q * self.head_dim)
                o_proj = (
                    fused_fp8_linear(attn_flat, lw.w_o, lw.s_o_1d, lw.s_o_1xN)
                    if self.fp8_weights
                    else F.linear(attn_flat, lw.w_o)
                )
            else:
                k_fa = (k_in.float() * k_sc).bfloat16() if is_fp8_kv else k_in
                v_fa = (v_in.float() * v_sc).bfloat16() if is_fp8_kv else v_in
                attn_out = pytorch_ext.flash_attention(
                    q,
                    k_fa,
                    v_fa,
                    causal=True,
                    window_size=lw.sliding_window,
                    causal_offset=pos_offset,
                )
                if self.fp8_weights:
                    attn_fp8, attn_scale = fused_bhsd_transpose_fp8_quant(attn_out)
                    o_proj = fused_fp8_linear_prequant(
                        attn_fp8, attn_scale, lw.w_o, lw.s_o_1d, lw.s_o_1xN, (batch, seq_q)
                    )
                else:
                    attn_flat = attn_out.transpose(1, 2).contiguous().view(
                        batch, seq_q, self.num_heads_q * self.head_dim
                    )
                    o_proj = F.linear(attn_flat, lw.w_o)
            if self.fp8_weights:
                mlp_fp8, mlp_scale = fused_add_rmsnorm_fp8_quant(
                    o_proj, residual, lw.post_attn_norm_w, self.rms_eps
                )
                gate_up = fused_fp8_linear_prequant(
                    mlp_fp8, mlp_scale, lw.w_gate_up, lw.s_gu_1d, lw.s_gu_1xN, (batch, seq_q)
                )
                act_fp8, act_scale = fused_swiglu_fp8_quant(gate_up)
                M_cur, K_down = act_fp8.shape
                N_down = lw.w_down.shape[0]
                if M_cur <= 16 and K_down >= 8192 and (K_down % 256 == 0) and (N_down % 16 == 0):
                    partials = fused_fp8_gemm_skinny_splitk(
                        act_fp8, act_scale, lw.w_down, lw.s_down_1d, split_k=4
                    )
                    res_2d = residual.view(M_cur, N_down)
                    if idx + 1 < self.num_layers:
                        normed_fp8, normed_scale = fused_splitk_reduce_add_rmsnorm_fp8_quant(
                            partials, res_2d, self.layers[idx + 1].input_norm_w, self.rms_eps
                        )
                    else:
                        normed = fused_splitk_reduce_add_rmsnorm(
                            partials, res_2d, self.final_norm_w, self.rms_eps
                        ).view(batch, seq_q, N_down)
                else:
                    down = fused_fp8_linear_prequant(
                        act_fp8, act_scale, lw.w_down, lw.s_down_1d, lw.s_down_1xN, (batch, seq_q)
                    )
                    if idx + 1 < self.num_layers:
                        normed_fp8, normed_scale = fused_add_rmsnorm_fp8_quant(
                            down, residual, self.layers[idx + 1].input_norm_w, self.rms_eps
                        )
                    else:
                        normed = fused_add_rmsnorm(down, residual, self.final_norm_w, self.rms_eps)
            else:
                normed_mlp = fused_add_rmsnorm(o_proj, residual, lw.post_attn_norm_w, self.rms_eps)
                gate_up = F.linear(normed_mlp, lw.w_gate_up)
                act = fused_swiglu(gate_up)
                down = F.linear(act, lw.w_down)
                next_norm_w = (
                    self.layers[idx + 1].input_norm_w
                    if idx + 1 < self.num_layers
                    else self.final_norm_w
                )
                normed = fused_add_rmsnorm(down, residual, next_norm_w, self.rms_eps)

        if last_token_only and seq_q > 1:
            normed = normed[:, -1:, :].contiguous()
        if self.fp8_weights and self.s_lm_1d is not None:
            return fused_fp8_linear(normed, self.lm_head, self.s_lm_1d, self.s_lm_1xN)
        return F.linear(normed, self.lm_head)

    def generate_greedy(self, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        batch, prompt_len = input_ids.shape
        k_caches, v_caches = self.alloc_kv_caches(
            batch, prompt_len + max_new_tokens, dtype=torch.bfloat16, device=input_ids.device
        )
        tokens = input_ids.clone()
        logits = self.forward_step(
            tokens, k_caches, v_caches, pos_offset=0, seq_kv_len=prompt_len, last_token_only=True
        )
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        tokens = torch.cat([tokens, next_tok], dim=-1)

        cur_len = prompt_len
        for _ in range(max_new_tokens - 1):
            logits = self.forward_step(
                next_tok, k_caches, v_caches, pos_offset=cur_len, seq_kv_len=cur_len + 1
            )
            cur_len += 1
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            tokens = torch.cat([tokens, next_tok], dim=-1)
        return tokens
