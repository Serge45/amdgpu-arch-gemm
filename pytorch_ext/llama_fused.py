"""Full-fusion BF16 Llama model runner backed by amdgpu_arch FlashAttention/FlashDecoding."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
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
    fused_fp8_skinny_wmma,
    fused_geglu,
    fused_geglu_fp8_quant,
    fused_rmsnorm,
    fused_rmsnorm_fp8_quant,
    fused_rope_kv_write,
    fused_splitk_reduce_add_rmsnorm,
    fused_splitk_reduce_add_rmsnorm_fp8_quant,
    fused_swiglu,
    fused_swiglu_fp8_quant,
    hip_flash_decode,
    skinny_wmma_splits,
)


def _quantize_weight_fp8_per_channel(
    w: torch.Tensor,
    fp8_max: float = 240.0,
    fp8_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if fp8_dtype is None:
        from amdgpu_arch.integrations import detect_device_target

        spec = detect_device_target(w.device)
        fp8_max = spec.fp8_max if spec is not None else 240.0
        dtype_name = spec.torch_fp8_dtype_name if spec is not None else "float8_e4m3fnuz"
        fp8_dtype = getattr(torch, dtype_name)
    w_f32 = w.float()
    scale_1d = (w_f32.abs().amax(dim=-1) / fp8_max).clamp(min=1e-6).contiguous()
    w_fp8 = (w_f32 / scale_1d.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(fp8_dtype).contiguous()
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
    pre_ff_norm_w: Optional[torch.Tensor] = None
    post_ff_norm_w: Optional[torch.Tensor] = None
    sliding_window: int = 0
    use_local_rope: bool = False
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
        rms_weight_offset: float = 0.0,
        is_geglu: bool = False,
        embed_scale: float = 1.0,
        attn_scale: float = 0.0,
        attn_logit_softcap: float = 0.0,
        final_logit_softcap: float = 0.0,
        local_cos_tab: Optional[torch.Tensor] = None,
        local_sin_tab: Optional[torch.Tensor] = None,
    ) -> None:
        _ensure_fused_loaded()
        from amdgpu_arch.integrations import detect_device_target

        spec = detect_device_target(embed_tokens.device)
        self.fp8_max = spec.fp8_max if spec is not None else 240.0
        self.fp8_dtype_name = spec.torch_fp8_dtype_name if spec is not None else "float8_e4m3fnuz"
        self.fp8_dtype = getattr(torch, self.fp8_dtype_name, None)
        self.has_asm_fa2 = spec.has_asm_fa2 if spec is not None else True
        self.use_gfx12_asm = spec is not None and spec.isa_dialect == "gfx12"
        self.has_hip_fd = spec is not None and spec.has_hip_fd
        self.has_asm_fd = spec.has_asm_fd if spec is not None else True
        self.has_skinny_fp8_wmma = spec is not None and spec.has_skinny_fp8_wmma
        self.has_skinny_fp8_mfma = spec.has_skinny_fp8_mfma if spec is not None else True

        self.embed_tokens = embed_tokens
        self.fp8_weights = fp8_weights
        self.rms_weight_offset = float(rms_weight_offset)
        self.is_geglu = bool(is_geglu)
        self.embed_scale = float(embed_scale)
        self.attn_scale = float(attn_scale)
        self.attn_logit_softcap = float(attn_logit_softcap)
        self.final_logit_softcap = float(final_logit_softcap)
        self.local_cos_tab = local_cos_tab
        self.local_sin_tab = local_sin_tab
        if fp8_weights and lm_head.dtype == torch.bfloat16:
            lm_fp8, lm_s1d, lm_s1n = _quantize_weight_fp8_per_channel(
                lm_head, fp8_max=self.fp8_max, fp8_dtype=self.fp8_dtype
            )
            self.lm_head = lm_fp8.to(embed_tokens.device)
            self.s_lm_1d: Optional[torch.Tensor] = lm_s1d.to(embed_tokens.device)
            self.s_lm_1xN: Optional[torch.Tensor] = self.s_lm_1d.view_as(lm_s1n)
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
        device: Optional[torch.device] = None,
    ) -> "FusedLlamaModel":
        from amdgpu_arch.integrations import detect_device_target

        cfg = hf_model.config
        source_device = next(hf_model.parameters()).device
        device = source_device if device is None else torch.device(device)
        spec = detect_device_target(device)
        num_heads_q = cfg.num_attention_heads
        num_heads_kv = cfg.num_key_value_heads
        cfg_hd = getattr(cfg, "head_dim", None)
        head_dim = int(cfg_hd) if cfg_hd is not None else (cfg.hidden_size // num_heads_q)
        rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-5))
        model_type = str(getattr(cfg, "model_type", "")).lower()
        is_gemma = model_type in ("gemma2", "gemma3_text")
        rms_weight_offset = 1.0 if is_gemma else 0.0
        hidden_act = str(getattr(cfg, "hidden_act", "silu")).lower()
        is_geglu = hidden_act in ("gelu_pytorch_tanh", "gelu_new", "gelu")
        embed_scale = math.sqrt(float(cfg.hidden_size)) if is_gemma else 1.0
        q_scalar = getattr(cfg, "query_pre_attn_scalar", None)
        attn_scale = (float(q_scalar) ** -0.5) if (q_scalar is not None and float(q_scalar) > 0.0) else 0.0
        attn_logit_softcap = float(getattr(cfg, "attn_logit_softcapping", 0.0) or 0.0)
        final_logit_softcap = float(getattr(cfg, "final_logit_softcapping", 0.0) or 0.0)

        rotary_local = getattr(hf_model.model, "rotary_emb_local", None)
        has_local_rope = (rotary_local is not None) or (model_type == "gemma3_text")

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
                qb_t = qb.data if qb is not None else torch.zeros(num_heads_q * head_dim, device=source_device, dtype=torch.bfloat16)
                kb_t = kb.data if kb is not None else torch.zeros(num_heads_kv * head_dim, device=source_device, dtype=torch.bfloat16)
                vb_t = vb.data if vb is not None else torch.zeros(num_heads_kv * head_dim, device=source_device, dtype=torch.bfloat16)
                b_qkv = torch.cat([qb_t, kb_t, vb_t], dim=0).to(torch.bfloat16).contiguous()
            q_norm_mod = getattr(attn, "q_norm", None)
            k_norm_mod = getattr(attn, "k_norm", None)
            q_norm_w = q_norm_mod.weight.data.to(torch.bfloat16).contiguous() if q_norm_mod is not None else None
            k_norm_w = k_norm_mod.weight.data.to(torch.bfloat16).contiguous() if k_norm_mod is not None else None
            pre_ff = getattr(layer, "pre_feedforward_layernorm", None)
            post_ff = getattr(layer, "post_feedforward_layernorm", None)
            pre_ff_norm_w = pre_ff.weight.data.contiguous() if pre_ff is not None else None
            post_ff_norm_w = post_ff.weight.data.contiguous() if post_ff is not None else None
            sliding_window = _get_layer_sliding_window(cfg, idx)
            use_local_rope = bool(has_local_rope and sliding_window > 0)
            w_gate_up = torch.cat(
                [mlp.gate_proj.weight.data, mlp.up_proj.weight.data],
                dim=0,
            ).contiguous()
            if fp8_weights:
                fp8_max = spec.fp8_max if spec is not None else 240.0
                fp8_dtype = getattr(
                    torch,
                    spec.torch_fp8_dtype_name if spec is not None else "float8_e4m3fnuz",
                )
                qkv_w, s_qkv_1d, s_qkv_1xN = _quantize_weight_fp8_per_channel(
                    w_qkv, fp8_max=fp8_max, fp8_dtype=fp8_dtype
                )
                o_w, s_o_1d, s_o_1xN = _quantize_weight_fp8_per_channel(
                    attn.o_proj.weight.data, fp8_max=fp8_max, fp8_dtype=fp8_dtype
                )
                gu_w, s_gu_1d, s_gu_1xN = _quantize_weight_fp8_per_channel(
                    w_gate_up, fp8_max=fp8_max, fp8_dtype=fp8_dtype
                )
                down_w, s_down_1d, s_down_1xN = _quantize_weight_fp8_per_channel(
                    mlp.down_proj.weight.data, fp8_max=fp8_max, fp8_dtype=fp8_dtype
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
                        pre_ff_norm_w=pre_ff_norm_w,
                        post_ff_norm_w=post_ff_norm_w,
                        sliding_window=sliding_window,
                        use_local_rope=use_local_rope,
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
                        pre_ff_norm_w=pre_ff_norm_w,
                        post_ff_norm_w=post_ff_norm_w,
                        sliding_window=sliding_window,
                        use_local_rope=use_local_rope,
                    )
                )

            if source_device != device:
                # Move the packed layer after quantizing on its source device.
                packed = layers[-1]
                for field in fields(packed):
                    tensor = getattr(packed, field.name)
                    if isinstance(tensor, torch.Tensor):
                        setattr(packed, field.name, tensor.to(device))

        rotary_emb = getattr(hf_model.model, "rotary_emb", None)
        if rotary_emb is None:
            rotary_emb = getattr(hf_model.model.layers[0].self_attn, "rotary_emb", None)
        if rotary_emb is None:
            raise ValueError("Could not locate rotary_emb on model or layer 0 self_attn")
        with torch.no_grad():
            dummy = torch.empty((1, max_seq_len, head_dim), device=source_device, dtype=torch.float32)
            pos_ids = torch.arange(max_seq_len, device=source_device, dtype=torch.long).unsqueeze(0)
            local_cos_tab: Optional[torch.Tensor] = None
            local_sin_tab: Optional[torch.Tensor] = None
            try:
                cos, sin = rotary_emb(dummy, pos_ids)
            except TypeError:
                rope_types = getattr(rotary_emb, "rope_type", None)
                if isinstance(rope_types, dict) and len(rope_types) > 0:
                    full_key = "full_attention" if "full_attention" in rope_types else next(iter(rope_types))
                    cos, sin = rotary_emb(dummy, pos_ids, layer_type=full_key)
                    if "sliding_attention" in rope_types:
                        lcos, lsin = rotary_emb(dummy, pos_ids, layer_type="sliding_attention")
                        local_cos_tab = lcos.squeeze(0).float().contiguous()
                        local_sin_tab = lsin.squeeze(0).float().contiguous()
                else:
                    cos, sin = rotary_emb(dummy, pos_ids, layer_type="full_attention")
            cos_tab = cos.squeeze(0).float().contiguous()
            sin_tab = sin.squeeze(0).float().contiguous()
            if rotary_local is not None:
                lcos, lsin = rotary_local(dummy, pos_ids)
                local_cos_tab = lcos.squeeze(0).float().contiguous()
                local_sin_tab = lsin.squeeze(0).float().contiguous()

        return cls(
            embed_tokens=hf_model.model.embed_tokens.weight.data.contiguous().to(device),
            lm_head=hf_model.lm_head.weight.data.contiguous(),
            final_norm_w=hf_model.model.norm.weight.data.contiguous().to(device),
            layers=layers,
            cos_tab=cos_tab.to(device),
            sin_tab=sin_tab.to(device),
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            rms_eps=rms_eps,
            fp8_weights=fp8_weights,
            rms_weight_offset=rms_weight_offset,
            is_geglu=is_geglu,
            embed_scale=embed_scale,
            attn_scale=attn_scale,
            attn_logit_softcap=attn_logit_softcap,
            final_logit_softcap=final_logit_softcap,
            local_cos_tab=local_cos_tab.to(device) if local_cos_tab is not None else None,
            local_sin_tab=local_sin_tab.to(device) if local_sin_tab is not None else None,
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
        seq_lens: Optional[Sequence[int]] = None,
        decode_length: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, seq_q = input_ids.shape
        if decode_length is not None and (not self.has_hip_fd or seq_q != 1 or seq_lens is not None):
            raise ValueError("device decode length requires uniform single-token HIP FlashDecoding")
        residual = F.embedding(input_ids, self.embed_tokens)
        if self.embed_scale != 1.0:
            residual = (residual.float() * self.embed_scale).to(residual.dtype)
        if self.fp8_weights:
            normed_fp8, normed_scale = fused_rmsnorm_fp8_quant(
                residual, self.layers[0].input_norm_w, self.rms_eps, self.rms_weight_offset
            )
            normed = None
        else:
            normed = fused_rmsnorm(
                residual, self.layers[0].input_norm_w, self.rms_eps, self.rms_weight_offset
            )
            normed_fp8 = None
            normed_scale = None

        is_fp8_kv = self.fp8_dtype is not None and k_caches[0].dtype == self.fp8_dtype
        max_cache_len = k_caches[0].shape[2]
        act_fn = fused_geglu if self.is_geglu else fused_swiglu
        act_fp8_fn = fused_geglu_fp8_quant if self.is_geglu else fused_swiglu_fp8_quant

        for idx, lw in enumerate(self.layers):
            k_sc = k_scales[idx] if k_scales is not None else 1.0
            v_sc = v_scales[idx] if v_scales is not None else 1.0
            cos_t = self.local_cos_tab if (lw.use_local_rope and self.local_cos_tab is not None) else self.cos_tab
            sin_t = self.local_sin_tab if (lw.use_local_rope and self.local_sin_tab is not None) else self.sin_tab

            qkv = (
                fused_fp8_linear_prequant(
                    normed_fp8, normed_scale, lw.w_qkv, lw.s_qkv_1d, lw.s_qkv_1xN, (batch, seq_q)
                )
                if self.fp8_weights
                else F.linear(normed, lw.w_qkv)
            )
            if seq_q == 1 and seq_lens is not None:
                attn_parts: List[torch.Tensor] = []
                for b in range(batch):
                    b_pos = int(seq_lens[b])
                    b_kv_len = b_pos + 1
                    qb = fused_rope_kv_write(
                        qkv[b : b + 1],
                        cos_t,
                        sin_t,
                        k_caches[idx][b : b + 1],
                        v_caches[idx][b : b + 1],
                        b_pos,
                        self.num_heads_q,
                        self.num_heads_kv,
                        self.head_dim,
                        k_sc,
                        v_sc,
                        qkv_bias=lw.b_qkv,
                        q_norm_w=lw.q_norm_w,
                        k_norm_w=lw.k_norm_w,
                        qk_norm_eps=self.rms_eps,
                        qk_norm_weight_offset=self.rms_weight_offset,
                    )
                    if self.has_hip_fd:
                        ob = hip_flash_decode(
                            qb, k_caches[idx][b:b + 1], v_caches[idx][b:b + 1],
                            length=b_kv_len, window_size=lw.sliding_window,
                            k_scale=k_sc, v_scale=v_sc, scale=self.attn_scale,
                            softcap=self.attn_logit_softcap,
                        )
                    else:
                        b_kv_start = max(0, b_kv_len - lw.sliding_window) if lw.sliding_window > 0 else 0
                        kb_in = k_caches[idx][b : b + 1, :, b_kv_start:b_kv_len, :].contiguous()
                        vb_in = v_caches[idx][b : b + 1, :, b_kv_start:b_kv_len, :].contiguous()
                        if self.has_asm_fd:
                            if is_fp8_kv:
                                ob = pytorch_ext.flash_decoding_fp8_kv(
                                    qb, kb_in, vb_in, k_scale=k_sc, v_scale=v_sc,
                                    softcap=self.attn_logit_softcap, scale=self.attn_scale,
                                )
                            else:
                                ob = pytorch_ext.flash_decoding(
                                    qb, kb_in, vb_in,
                                    softcap=self.attn_logit_softcap, scale=self.attn_scale,
                                )
                        else:
                            k_sdpa = (kb_in.float() * k_sc).bfloat16() if is_fp8_kv else kb_in
                            v_sdpa = (vb_in.float() * v_sc).bfloat16() if is_fp8_kv else vb_in
                            ob = F.scaled_dot_product_attention(
                                qb,
                                k_sdpa,
                                v_sdpa,
                                is_causal=False,
                                enable_gqa=(self.num_heads_q != self.num_heads_kv),
                                scale=self.attn_scale if self.attn_scale > 0 else None,
                            )
                    attn_parts.append(ob)
                attn_out = torch.cat(attn_parts, dim=0)
                attn_flat = attn_out.view(batch, 1, self.num_heads_q * self.head_dim)
                o_proj = (
                    fused_fp8_linear(attn_flat, lw.w_o, lw.s_o_1d, lw.s_o_1xN)
                    if self.fp8_weights
                    else F.linear(attn_flat, lw.w_o)
                )
            else:
                q = fused_rope_kv_write(
                    qkv,
                    cos_t,
                    sin_t,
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
                    qk_norm_weight_offset=self.rms_weight_offset,
                    decode_length=decode_length,
                )

                use_hip_decode = seq_q == 1 and self.has_hip_fd
                kv_start = 0
                if seq_q == 1 and lw.sliding_window > 0 and seq_kv_len > lw.sliding_window:
                    kv_start = seq_kv_len - lw.sliding_window

                k_in = (
                    k_caches[idx]
                    if use_hip_decode or (kv_start == 0 and seq_kv_len == max_cache_len)
                    else k_caches[idx][:, :, kv_start:seq_kv_len, :].contiguous()
                )
                v_in = (
                    v_caches[idx]
                    if use_hip_decode or (kv_start == 0 and seq_kv_len == max_cache_len)
                    else v_caches[idx][:, :, kv_start:seq_kv_len, :].contiguous()
                )

                if seq_q == 1:
                    if use_hip_decode:
                        attn_out = hip_flash_decode(
                            q, k_in, v_in,
                            length=seq_kv_len, lengths=decode_length.expand(batch) if decode_length is not None else None,
                            window_size=lw.sliding_window,
                            k_scale=k_sc, v_scale=v_sc, scale=self.attn_scale,
                            softcap=self.attn_logit_softcap,
                        )
                    elif self.has_asm_fd:
                        if is_fp8_kv:
                            attn_out = pytorch_ext.flash_decoding_fp8_kv(
                                q, k_in, v_in, k_scale=k_sc, v_scale=v_sc,
                                softcap=self.attn_logit_softcap, scale=self.attn_scale,
                            )
                        else:
                            attn_out = pytorch_ext.flash_decoding(
                                q, k_in, v_in,
                                softcap=self.attn_logit_softcap, scale=self.attn_scale,
                            )
                    else:
                        k_sdpa = (k_in.float() * k_sc).bfloat16() if is_fp8_kv else k_in
                        v_sdpa = (v_in.float() * v_sc).bfloat16() if is_fp8_kv else v_in
                        attn_out = F.scaled_dot_product_attention(
                            q,
                            k_sdpa,
                            v_sdpa,
                            is_causal=False,
                            enable_gqa=(self.num_heads_q != self.num_heads_kv),
                            scale=self.attn_scale if self.attn_scale > 0 else None,
                        )
                    attn_flat = attn_out.view(batch, 1, self.num_heads_q * self.head_dim)
                    o_proj = (
                        fused_fp8_linear(attn_flat, lw.w_o, lw.s_o_1d, lw.s_o_1xN)
                        if self.fp8_weights
                        else F.linear(attn_flat, lw.w_o)
                    )
                else:
                    k_fa = (k_in.float() * k_sc).bfloat16() if is_fp8_kv else k_in
                    v_fa = (v_in.float() * v_sc).bfloat16() if is_fp8_kv else v_in
                    use_asm = self.has_asm_fa2
                    if use_asm and self.use_gfx12_asm:
                        from pytorch_ext.gfx12_fa2 import prefer_asm_prefill

                        use_asm = (pos_offset == 0 and not lw.sliding_window and
                                   not self.attn_logit_softcap and prefer_asm_prefill(q, k_fa))
                    if use_asm:
                        attn_out = pytorch_ext.flash_attention(
                            q,
                            k_fa,
                            v_fa,
                            causal=True,
                            window_size=lw.sliding_window,
                            causal_offset=pos_offset,
                            softcap=self.attn_logit_softcap,
                            scale=self.attn_scale,
                        )
                    else:
                        attn_out = F.scaled_dot_product_attention(
                            q,
                            k_fa,
                            v_fa,
                            is_causal=True,
                            enable_gqa=(self.num_heads_q != self.num_heads_kv),
                            scale=self.attn_scale if self.attn_scale > 0 else None,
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

            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < self.num_layers
                else self.final_norm_w
            )
            if lw.pre_ff_norm_w is not None:
                o_proj = fused_rmsnorm(
                    o_proj, lw.post_attn_norm_w, self.rms_eps, self.rms_weight_offset
                )
                if self.fp8_weights:
                    mlp_fp8, mlp_scale = fused_add_rmsnorm_fp8_quant(
                        o_proj, residual, lw.pre_ff_norm_w, self.rms_eps, self.rms_weight_offset
                    )
                    gate_up = fused_fp8_linear_prequant(
                        mlp_fp8, mlp_scale, lw.w_gate_up, lw.s_gu_1d, lw.s_gu_1xN, (batch, seq_q)
                    )
                    act_fp8, act_scale = act_fp8_fn(gate_up)
                    down = fused_fp8_linear_prequant(
                        act_fp8, act_scale, lw.w_down, lw.s_down_1d, lw.s_down_1xN, (batch, seq_q)
                    )
                    down = fused_rmsnorm(
                        down, lw.post_ff_norm_w, self.rms_eps, self.rms_weight_offset
                    )
                    if idx + 1 < self.num_layers:
                        normed_fp8, normed_scale = fused_add_rmsnorm_fp8_quant(
                            down, residual, next_norm_w, self.rms_eps, self.rms_weight_offset
                        )
                    else:
                        normed = fused_add_rmsnorm(
                            down, residual, next_norm_w, self.rms_eps, self.rms_weight_offset
                        )
                else:
                    normed_mlp = fused_add_rmsnorm(
                        o_proj, residual, lw.pre_ff_norm_w, self.rms_eps, self.rms_weight_offset
                    )
                    gate_up = F.linear(normed_mlp, lw.w_gate_up)
                    act = act_fn(gate_up)
                    down = F.linear(act, lw.w_down)
                    down = fused_rmsnorm(
                        down, lw.post_ff_norm_w, self.rms_eps, self.rms_weight_offset
                    )
                    normed = fused_add_rmsnorm(
                        down, residual, next_norm_w, self.rms_eps, self.rms_weight_offset
                    )
            elif self.fp8_weights:
                mlp_fp8, mlp_scale = fused_add_rmsnorm_fp8_quant(
                    o_proj, residual, lw.post_attn_norm_w, self.rms_eps, self.rms_weight_offset
                )
                gate_up = fused_fp8_linear_prequant(
                    mlp_fp8, mlp_scale, lw.w_gate_up, lw.s_gu_1d, lw.s_gu_1xN, (batch, seq_q)
                )
                act_fp8, act_scale = act_fp8_fn(gate_up)
                M_cur, K_down = act_fp8.shape
                N_down = lw.w_down.shape[0]
                use_mfma_splitk = (
                    self.has_skinny_fp8_mfma and M_cur <= 16 and K_down >= 8192
                    and K_down % 256 == 0 and N_down % 16 == 0
                )
                wmma_splits = (
                    skinny_wmma_splits(M_cur, N_down, K_down)
                    if self.has_skinny_fp8_wmma and K_down >= 8192 and self.rms_weight_offset == 0
                    else 0
                )
                if use_mfma_splitk or wmma_splits:
                    if wmma_splits:
                        partials = fused_fp8_skinny_wmma(
                            act_fp8, act_scale, lw.w_down, lw.s_down_1d, wmma_splits,
                            return_partials=True,
                        )
                    else:
                        partials = fused_fp8_gemm_skinny_splitk(
                            act_fp8, act_scale, lw.w_down, lw.s_down_1d, split_k=4
                        )
                    res_2d = residual.view(M_cur, N_down)
                    if idx + 1 < self.num_layers:
                        normed_fp8, normed_scale = fused_splitk_reduce_add_rmsnorm_fp8_quant(
                            partials, res_2d, next_norm_w, self.rms_eps
                        )
                    else:
                        normed = fused_splitk_reduce_add_rmsnorm(
                            partials, res_2d, next_norm_w, self.rms_eps
                        ).view(batch, seq_q, N_down)
                else:
                    down = fused_fp8_linear_prequant(
                        act_fp8, act_scale, lw.w_down, lw.s_down_1d, lw.s_down_1xN, (batch, seq_q)
                    )
                    if idx + 1 < self.num_layers:
                        normed_fp8, normed_scale = fused_add_rmsnorm_fp8_quant(
                            down, residual, next_norm_w, self.rms_eps, self.rms_weight_offset
                        )
                    else:
                        normed = fused_add_rmsnorm(
                            down, residual, next_norm_w, self.rms_eps, self.rms_weight_offset
                        )
            else:
                normed_mlp = fused_add_rmsnorm(
                    o_proj, residual, lw.post_attn_norm_w, self.rms_eps, self.rms_weight_offset
                )
                gate_up = F.linear(normed_mlp, lw.w_gate_up)
                act = act_fn(gate_up)
                down = F.linear(act, lw.w_down)
                normed = fused_add_rmsnorm(
                    down, residual, next_norm_w, self.rms_eps, self.rms_weight_offset
                )

        if last_token_only and seq_q > 1:
            normed = normed[:, -1:, :].contiguous()
        if self.fp8_weights and self.s_lm_1d is not None:
            logits = fused_fp8_linear(normed, self.lm_head, self.s_lm_1d, self.s_lm_1xN)
        else:
            logits = F.linear(normed, self.lm_head)
        if self.final_logit_softcap > 0.0:
            logits = (
                torch.tanh(logits.float() / self.final_logit_softcap) * self.final_logit_softcap
            ).to(logits.dtype)
        return logits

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
