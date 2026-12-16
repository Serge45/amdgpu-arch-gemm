"""End-to-end Llama-3-8B comparison: pytorch_ext vs PyTorch default SDPA (AOTriton)."""

from __future__ import annotations

import argparse
import os
import types
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, StaticCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import pytorch_ext


def amdgpu_arch_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
):
    """HuggingFace attention hook calling pytorch_ext.attention ([B, H, S, D] -> [B, S, H, D])."""
    seq_q = query.shape[2]
    causal = (seq_q > 1) if is_causal is None else bool(is_causal)
    attn_output = pytorch_ext.attention(query, key, value, causal=causal)
    if seq_q == 1:
        return attn_output.view(query.shape[0], 1, query.shape[1], query.shape[3]), None
    return attn_output.transpose(1, 2).contiguous(), None


def amdgpu_arch_fp8_kv_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
):
    """HuggingFace attention hook calling flash_decoding_fp8_kv for FP8 StaticCache."""
    k_scale, v_scale = getattr(module, "_fp8_kv_scale", (1.0, 1.0))
    attn_output = pytorch_ext.flash_decoding_fp8_kv(
        query, key, value, k_scale=k_scale, v_scale=v_scale
    )
    return attn_output.view(query.shape[0], 1, query.shape[1], query.shape[3]), None


def set_attn_impl(model: torch.nn.Module, impl: str) -> None:
    model.config._attn_implementation = impl
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = impl


def bench_cuda_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def build_kv_cache(
    model: torch.nn.Module, batch: int, seq_kv: int, device: torch.device, dtype: torch.dtype
) -> DynamicCache:
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = getattr(
        model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads
    )
    cache = DynamicCache()
    for layer_idx in range(num_layers):
        k = torch.randn(batch, num_kv_heads, seq_kv, head_dim, device=device, dtype=dtype) * 0.1
        v = torch.randn(batch, num_kv_heads, seq_kv, head_dim, device=device, dtype=dtype) * 0.1
        cache.update(k, v, layer_idx)
    return cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="NousResearch/Meta-Llama-3-8B-Instruct",
        help="HuggingFace model ID",
    )
    args = parser.parse_args()

    ALL_ATTENTION_FUNCTIONS["amdgpu_arch"] = amdgpu_arch_attention_forward
    ALL_ATTENTION_FUNCTIONS["amdgpu_arch_fp8_kv"] = amdgpu_arch_fp8_kv_attention_forward

    print(f"PyTorch: {torch.__version__}, Device: {torch.cuda.get_device_name(0)}")
    print(f"HF_HOME: {os.environ.get('HF_HOME')}")
    print(f"AMDGPU_ARCH_CACHE_DIR: {os.environ.get('AMDGPU_ARCH_CACHE_DIR')}")
    print(f"Loading model: {args.model} ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    H_q = model.config.num_attention_heads
    H_kv = model.config.num_key_value_heads
    D = getattr(model.config, "head_dim", model.config.hidden_size // H_q)

    # ------------------------------------------------------------------
    # Test 1: Real Prompt Greedy Generation & Prefill Logits Equivalence
    # ------------------------------------------------------------------
    print("\n=== Test 1: Real Prompt Greedy Generation & Logits Equivalence ===")
    prompt = "Explain how FlashAttention reduces HBM memory bandwidth in modern GPUs in three concise sentences."
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.inference_mode():
        set_attn_impl(model, "sdpa")
        logits_sdpa = model(**inputs, use_cache=False).logits
        gen_sdpa = model.generate(
            **inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )

        set_attn_impl(model, "amdgpu_arch")
        logits_ours = model(**inputs, use_cache=False).logits
        gen_ours = model.generate(
            **inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )

    diff = (logits_ours.float() - logits_sdpa.float()).abs()
    print(f"Prefill Logits max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}")
    tok_match = (gen_ours == gen_sdpa).sum().item()
    tok_total = gen_sdpa.numel()
    print(f"Generated Token ID Exact Match: {tok_match}/{tok_total} ({100.0 * tok_match / tok_total:.1f}%)")
    print(f"[SDPA]       {tokenizer.decode(gen_sdpa[0], skip_special_tokens=True)!r}")
    print(f"[amdgpu_arch]{tokenizer.decode(gen_ours[0], skip_special_tokens=True)!r}")

    # ------------------------------------------------------------------
    # Test 2: End-to-End Llama-3-8B Prefill (TTFT)
    # ------------------------------------------------------------------
    print("\n=== Test 2: End-to-End Llama-3-8B Prefill (TTFT) ===")
    with torch.inference_mode():
        for B, S in ((1, 2048), (1, 4096)):
            input_ids = torch.randint(100, 10000, (B, S), device=device, dtype=torch.long)
            set_attn_impl(model, "sdpa")
            ms_sdpa = bench_cuda_ms(lambda: model(input_ids=input_ids, use_cache=False), warmup=3, iters=10)
            set_attn_impl(model, "amdgpu_arch")
            ms_ours = bench_cuda_ms(lambda: model(input_ids=input_ids, use_cache=False), warmup=3, iters=10)
            print(
                f"Prefill B={B} S={S}: "
                f"SDPA={ms_sdpa:.2f} ms ({B*S/(ms_sdpa/1e3):.0f} tok/s) | "
                f"Ours={ms_ours:.2f} ms ({B*S/(ms_ours/1e3):.0f} tok/s) | "
                f"Speedup={ms_sdpa/ms_ours:.2f}x"
            )

    # ------------------------------------------------------------------
    # Test 3: End-to-End Llama-3-8B Decode (TPOT / tok/s)
    # ------------------------------------------------------------------
    print("\n=== Test 3: End-to-End Llama-3-8B Decode (TPOT / tok/s) ===")
    with torch.inference_mode():
        for B, S_kv in ((1, 4096), (1, 8192), (8, 4096), (8, 8192)):
            cache = build_kv_cache(model, B, S_kv, device, torch.bfloat16)
            dec_ids = torch.randint(100, 10000, (B, 1), device=device, dtype=torch.long)
            cache_pos = torch.tensor([S_kv], device=device, dtype=torch.long)

            def run_decode_step():
                model(
                    input_ids=dec_ids,
                    past_key_values=cache,
                    cache_position=cache_pos,
                    use_cache=True,
                )
                cache.crop(-1)

            set_attn_impl(model, "sdpa")
            ms_sdpa = bench_cuda_ms(run_decode_step, warmup=5, iters=30)
            set_attn_impl(model, "amdgpu_arch")
            ms_ours = bench_cuda_ms(run_decode_step, warmup=5, iters=30)
            print(
                f"Decode B={B} S_kv={S_kv}: "
                f"SDPA={ms_sdpa:.2f} ms/tok ({B/(ms_sdpa/1e3):.1f} tok/s) | "
                f"Ours={ms_ours:.2f} ms/tok ({B/(ms_ours/1e3):.1f} tok/s) | "
                f"Speedup={ms_sdpa/ms_ours:.2f}x"
            )
            del cache
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Test 4: Isolated 32-Layer Attention Portion Breakdown
    # ------------------------------------------------------------------
    print("\n=== Test 4: Isolated 32-Layer Attention Breakdown (S_kv=8192) ===")
    num_layers = model.config.num_hidden_layers
    H_q = model.config.num_attention_heads
    H_kv = model.config.num_key_value_heads
    D = getattr(model.config, "head_dim", model.config.hidden_size // H_q)
    with torch.inference_mode():
        for B in (1, 8):
            q = torch.randn(B, H_q, 1, D, device=device, dtype=torch.bfloat16)
            k = torch.randn(B, H_kv, 8192, D, device=device, dtype=torch.bfloat16)
            v = torch.randn(B, H_kv, 8192, D, device=device, dtype=torch.bfloat16)
            ms_attn_sdpa = bench_cuda_ms(
                lambda: [F.scaled_dot_product_attention(q, k, v, enable_gqa=True) for _ in range(num_layers)],
                warmup=5,
                iters=20,
            )
            ms_attn_ours = bench_cuda_ms(
                lambda: [pytorch_ext.attention(q, k, v) for _ in range(num_layers)],
                warmup=5,
                iters=20,
            )
            print(
                f"32x Attention Decode B={B} S_kv=8192: "
                f"SDPA={ms_attn_sdpa:.2f} ms | Ours={ms_attn_ours:.2f} ms | "
                f"Attn Speedup={ms_attn_sdpa/ms_attn_ours:.2f}x"
            )

    # ------------------------------------------------------------------
    # Test 5: HIP Graph (torch.cuda.CUDAGraph) + StaticCache Decode
    # ------------------------------------------------------------------
    print("\n=== Test 5: HIP Graph (CUDAGraph) + StaticCache Llama-3-8B Decode ===")
    with torch.inference_mode():
        for B, S_kv in ((1, 4096), (1, 8192), (8, 4096), (8, 8192)):
            torch.manual_seed(42)
            cache = StaticCache(config=model.config, max_cache_len=S_kv + 1)
            init_pos = torch.arange(S_kv, device=device, dtype=torch.long)
            for layer_idx in range(num_layers):
                k_init = torch.randn(B, H_kv, S_kv, D, device=device, dtype=torch.bfloat16) * 0.1
                v_init = torch.randn(B, H_kv, S_kv, D, device=device, dtype=torch.bfloat16) * 0.1
                cache.update(k_init, v_init, layer_idx, cache_kwargs={"cache_position": init_pos})

            def _fixed_slot_update(self, key_states, value_states, *args, **kwargs):
                self.keys[:, :, -1:, :].copy_(key_states)
                self.values[:, :, -1:, :].copy_(value_states)
                return self.keys, self.values

            for layer in cache.layers:
                layer.update = types.MethodType(_fixed_slot_update, layer)

            dec_ids = torch.randint(100, 10000, (B, 1), device=device, dtype=torch.long)
            cache_pos = torch.tensor([S_kv], device=device, dtype=torch.long)
            pos_ids = torch.full((B, 1), S_kv, device=device, dtype=torch.long)

            graph_results = {}
            for impl in ("sdpa", "amdgpu_arch"):
                set_attn_impl(model, impl)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        model(
                            input_ids=dec_ids,
                            position_ids=pos_ids,
                            past_key_values=cache,
                            cache_position=cache_pos,
                            use_cache=True,
                        )
                torch.cuda.current_stream().wait_stream(s)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_logits = model(
                        input_ids=dec_ids,
                        position_ids=pos_ids,
                        past_key_values=cache,
                        cache_position=cache_pos,
                        use_cache=True,
                    ).logits

                ms_graph = bench_cuda_ms(lambda: g.replay(), warmup=10, iters=50)
                graph_results[impl] = (ms_graph, out_logits.detach().clone())
                del g
                torch.cuda.synchronize()

            ms_sdpa_g, logits_sdpa_g = graph_results["sdpa"]
            ms_ours_g, logits_ours_g = graph_results["amdgpu_arch"]
            max_diff = (logits_ours_g.float() - logits_sdpa_g.float()).abs().max().item()
            top1_match = (logits_ours_g.argmax(dim=-1) == logits_sdpa_g.argmax(dim=-1)).sum().item()
            print(
                f"HIP Graph Decode B={B} S_kv={S_kv}: "
                f"SDPA={ms_sdpa_g:.2f} ms/tok ({B/(ms_sdpa_g/1e3):.1f} tok/s) | "
                f"Ours={ms_ours_g:.2f} ms/tok ({B/(ms_ours_g/1e3):.1f} tok/s) | "
                f"Speedup={ms_sdpa_g/ms_ours_g:.2f}x | "
                f"max_diff={max_diff:.4f} | top1={top1_match}/{B}"
            )
            del cache
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Test 6: FP8 E4M3FNUZ KV-Cache FlashDecoding & Llama-3-8B HIP Graph
    # ------------------------------------------------------------------
    print("\n=== Test 6: FP8 E4M3FNUZ KV-Cache FlashDecoding & Llama-3-8B HIP Graph ===")
    with torch.inference_mode():
        # 6a. Numerical verification vs FP32 reference (D=64 & D=128, unaligned S_kv=1973)
        for D_t in (64, 128):
            q_t = torch.randn(2, 32, 1, D_t, device=device, dtype=torch.bfloat16) * 0.5
            k_f32 = torch.randn(2, 8, 1973, D_t, device=device, dtype=torch.float32) * 0.5
            v_f32 = torch.randn(2, 8, 1973, D_t, device=device, dtype=torch.float32) * 0.5
            k_sc, v_sc = 0.35, 0.45
            k_fp8 = (k_f32 / k_sc).to(torch.float8_e4m3fnuz)
            v_fp8 = (v_f32 / v_sc).to(torch.float8_e4m3fnuz)
            out_fp8 = pytorch_ext.flash_decoding_fp8_kv(
                q_t, k_fp8, v_fp8, k_scale=k_sc, v_scale=v_sc
            )
            ref_fp8 = F.scaled_dot_product_attention(
                q_t.float(),
                k_fp8.float() * k_sc,
                v_fp8.float() * v_sc,
                enable_gqa=True,
            ).bfloat16()
            max_err = (out_fp8.float() - ref_fp8.float()).abs().max().item()
            assert torch.allclose(out_fp8.float(), ref_fp8.float(), atol=3e-2, rtol=3e-2), (
                f"FP8 KV D={D_t} mismatch: max_err={max_err}"
            )
            print(f"[PASS] FP8 KV FlashDecoding BF16 Q D={D_t} S_kv=1973: max_diff={max_err:.6f}")

        # 6b. Isolated 32x Attention Decode: BF16 vs FP8 KV (S_kv=8192)
        for B in (1, 8):
            q_a = torch.randn(B, H_q, 1, D, device=device, dtype=torch.bfloat16)
            k_bf = torch.randn(B, H_kv, 8192, D, device=device, dtype=torch.bfloat16)
            v_bf = torch.randn(B, H_kv, 8192, D, device=device, dtype=torch.bfloat16)
            k_fp8 = k_bf.to(torch.float8_e4m3fnuz)
            v_fp8 = v_bf.to(torch.float8_e4m3fnuz)
            ms_bf16 = bench_cuda_ms(
                lambda: [pytorch_ext.flash_decoding(q_a, k_bf, v_bf) for _ in range(num_layers)],
                warmup=5,
                iters=20,
            )
            ms_fp8 = bench_cuda_ms(
                lambda: [pytorch_ext.flash_decoding_fp8_kv(q_a, k_fp8, v_fp8, 1.0, 1.0) for _ in range(num_layers)],
                warmup=5,
                iters=20,
            )
            print(
                f"32x Attention Decode B={B} S_kv=8192: "
                f"BF16 KV={ms_bf16:.2f} ms | FP8 KV={ms_fp8:.2f} ms | "
                f"FP8/BF16 Speedup={ms_bf16/ms_fp8:.2f}x"
            )

        # 6c. End-to-End Llama-3-8B HIP Graph Decode with FP8 KV-Cache
        for B, S_kv in ((1, 8192), (8, 8192)):
            torch.manual_seed(42)
            bf16_cache = StaticCache(config=model.config, max_cache_len=S_kv + 1)
            fp8_cache = StaticCache(config=model.config, max_cache_len=S_kv + 1)
            init_pos = torch.arange(S_kv, device=device, dtype=torch.long)

            for layer_idx in range(num_layers):
                k_init = torch.randn(B, H_kv, S_kv, D, device=device, dtype=torch.bfloat16) * 0.1
                v_init = torch.randn(B, H_kv, S_kv, D, device=device, dtype=torch.bfloat16) * 0.1
                bf16_cache.update(k_init, v_init, layer_idx, cache_kwargs={"cache_position": init_pos})

                k_sc = max(k_init.abs().max().item() / 240.0, 0.05)
                v_sc = max(v_init.abs().max().item() / 240.0, 0.05)
                k_init_fp8 = (k_init.float() / k_sc).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz)
                v_init_fp8 = (v_init.float() / v_sc).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz)
                fp8_cache.update(k_init_fp8, v_init_fp8, layer_idx, cache_kwargs={"cache_position": init_pos})

                fp8_layer = fp8_cache.layers[layer_idx]
                fp8_layer.k_scale = k_sc
                fp8_layer.v_scale = v_sc
                model.model.layers[layer_idx].self_attn._fp8_kv_scale = (k_sc, v_sc)

            def _fixed_slot_bf16(self, key_states, value_states, *args, **kwargs):
                self.keys[:, :, -1:, :].copy_(key_states)
                self.values[:, :, -1:, :].copy_(value_states)
                return self.keys, self.values

            def _fixed_slot_fp8(self, key_states, value_states, *args, **kwargs):
                self.keys[:, :, -1:, :].copy_(
                    (key_states.float() / self.k_scale).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz)
                )
                self.values[:, :, -1:, :].copy_(
                    (value_states.float() / self.v_scale).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz)
                )
                return self.keys, self.values

            for layer in bf16_cache.layers:
                layer.update = types.MethodType(_fixed_slot_bf16, layer)
            for layer in fp8_cache.layers:
                layer.update = types.MethodType(_fixed_slot_fp8, layer)

            dec_ids = torch.randint(100, 10000, (B, 1), device=device, dtype=torch.long)
            cache_pos = torch.tensor([S_kv], device=device, dtype=torch.long)
            pos_ids = torch.full((B, 1), S_kv, device=device, dtype=torch.long)

            def _capture_and_bench(impl_name: str, kv_cache: StaticCache):
                set_attn_impl(model, impl_name)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        model(
                            input_ids=dec_ids,
                            position_ids=pos_ids,
                            past_key_values=kv_cache,
                            cache_position=cache_pos,
                            use_cache=True,
                        )
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    logits = model(
                        input_ids=dec_ids,
                        position_ids=pos_ids,
                        past_key_values=kv_cache,
                        cache_position=cache_pos,
                        use_cache=True,
                    ).logits
                ms = bench_cuda_ms(lambda: g.replay(), warmup=10, iters=50)
                out_clone = logits.detach().clone()
                del g
                torch.cuda.synchronize()
                return ms, out_clone

            ms_sdpa_ref, logits_ref = _capture_and_bench("sdpa", bf16_cache)
            ms_fp8_g, logits_fp8_g = _capture_and_bench("amdgpu_arch_fp8_kv", fp8_cache)
            max_diff = (logits_fp8_g.float() - logits_ref.float()).abs().max().item()
            top1_match = (logits_fp8_g.argmax(dim=-1) == logits_ref.argmax(dim=-1)).sum().item()
            print(
                f"HIP Graph FP8-KV Decode B={B} S_kv={S_kv}: "
                f"BF16 SDPA={ms_sdpa_ref:.2f} ms/tok ({B/(ms_sdpa_ref/1e3):.1f} tok/s) | "
                f"FP8-KV Ours={ms_fp8_g:.2f} ms/tok ({B/(ms_fp8_g/1e3):.1f} tok/s) | "
                f"Speedup={ms_sdpa_ref/ms_fp8_g:.2f}x | "
                f"max_diff={max_diff:.4f} | top1={top1_match}/{B}"
            )
            del bf16_cache, fp8_cache
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
