"""End-to-end Phase 1 FusedLlamaModel benchmark on MI300X (vs HuggingFace SDPA)."""

from __future__ import annotations

import argparse
import types
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from pytorch_ext.fused_ops import (
    fused_add_rmsnorm,
    fused_dynamic_fp8_quant,
    fused_fp8_linear_gemv,
    fused_rmsnorm,
    fused_rope_kv_write,
    fused_swiglu,
)
from pytorch_ext.llama_fused import FusedLlamaModel


def bench_cuda_ms(fn, warmup: int = 10, iters: int = 50) -> float:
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


def verify_fused_kernels(device: torch.device) -> None:
    print("\n=== Test 1: Fused HIP Kernel Unit Verification ===")
    torch.manual_seed(0)

    # 1. fused_rmsnorm
    x = torch.randn(4, 4096, device=device, dtype=torch.bfloat16)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16)
    out = fused_rmsnorm(x, w, 1e-5)
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).bfloat16()
    diff = (out.float() - ref.float()).abs().max().item()
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2), f"rmsnorm diff={diff}"
    print(f"[PASS] fused_rmsnorm: max_diff={diff:.6f}")

    # 2. fused_add_rmsnorm
    res = torch.randn(4, 4096, device=device, dtype=torch.bfloat16)
    res_ref = res.clone()
    out_ar = fused_add_rmsnorm(x, res, w, 1e-5)
    res_sum = (res_ref.float() + x.float()).bfloat16()
    ref_ar = (res_sum.float() * torch.rsqrt(res_sum.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).bfloat16()
    diff_res = (res.float() - res_sum.float()).abs().max().item()
    diff_ar = (out_ar.float() - ref_ar.float()).abs().max().item()
    assert torch.allclose(out_ar.float(), ref_ar.float(), atol=2e-2, rtol=2e-2), f"add_rmsnorm diff={diff_ar}"
    print(f"[PASS] fused_add_rmsnorm: res_diff={diff_res:.6f}, norm_diff={diff_ar:.6f}")

    # 3. fused_swiglu
    gu = torch.randn(4, 28672, device=device, dtype=torch.bfloat16)
    out_sg = fused_swiglu(gu)
    ref_sg = (F.silu(gu[:, :14336].float()) * gu[:, 14336:].float()).bfloat16()
    diff_sg = (out_sg.float() - ref_sg.float()).abs().max().item()
    assert torch.allclose(out_sg.float(), ref_sg.float(), atol=2e-2, rtol=2e-2), f"swiglu diff={diff_sg}"
    print(f"[PASS] fused_swiglu: max_diff={diff_sg:.6f}")

    # 4. fused_rope_kv_write (BF16 & FP8)
    B, S, Hq, Hkv, D, max_len = 2, 1, 32, 8, 128, 32
    qkv = torch.randn(B, S, (Hq + 2 * Hkv) * D, device=device, dtype=torch.bfloat16) * 0.5
    cos = torch.randn(max_len, D, device=device, dtype=torch.float32)
    sin = torch.randn(max_len, D, device=device, dtype=torch.float32)
    kc = torch.zeros(B, Hkv, max_len, D, device=device, dtype=torch.bfloat16)
    vc = torch.zeros(B, Hkv, max_len, D, device=device, dtype=torch.bfloat16)
    q_out = fused_rope_kv_write(qkv, cos, sin, kc, vc, 7, Hq, Hkv, D, 1.0, 1.0)

    def _ref_rot(t):
        t1, t2 = t[..., : D // 2], t[..., D // 2 :]
        return torch.cat([-t2, t1], dim=-1)

    q_raw = qkv[:, :, : Hq * D].view(B, S, Hq, D).transpose(1, 2).float()
    k_raw = qkv[:, :, Hq * D : (Hq + Hkv) * D].view(B, S, Hkv, D).transpose(1, 2).float()
    v_raw = qkv[:, :, (Hq + Hkv) * D :].view(B, S, Hkv, D).transpose(1, 2).float()
    c_pos = cos[7:8].view(1, 1, 1, D)
    s_pos = sin[7:8].view(1, 1, 1, D)
    q_ref = (q_raw * c_pos + _ref_rot(q_raw) * s_pos).bfloat16()
    k_ref = (k_raw * c_pos + _ref_rot(k_raw) * s_pos).bfloat16()
    diff_q = (q_out.float() - q_ref.float()).abs().max().item()
    diff_k = (kc[:, :, 7:8, :].float() - k_ref.float()).abs().max().item()
    diff_v = (vc[:, :, 7:8, :].float() - v_raw.bfloat16().float()).abs().max().item()
    assert diff_q < 2e-2 and diff_k < 2e-2 and diff_v < 2e-2
    print(f"[PASS] fused_rope_kv_write (BF16): q_diff={diff_q:.6f}, k_diff={diff_k:.6f}, v_diff={diff_v:.6f}")

    # 5. fused_fp8_linear_gemv (M=1 & M=8) and dynamic_fp8_quant + _scaled_mm
    for M_t, N_t, K_t in ((1, 6144, 4096), (8, 4096, 14336)):
        xt = torch.randn(M_t, K_t, device=device, dtype=torch.bfloat16) * 0.5
        wt = torch.randn(N_t, K_t, device=device, dtype=torch.bfloat16) * 0.1
        sc = (wt.float().abs().amax(dim=-1) / 240.0).clamp(min=1e-6).contiguous()
        w8 = (wt.float() / sc.unsqueeze(-1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz).contiguous()
        out_g = fused_fp8_linear_gemv(xt, w8, sc)
        ref_g = (xt.float() @ (w8.float() * sc.unsqueeze(-1)).t()).bfloat16()
        diff_g = (out_g.float() - ref_g.float()).abs().max().item()
        assert torch.allclose(out_g.float(), ref_g.float(), atol=5e-2, rtol=5e-2), f"gemv diff={diff_g}"
        print(f"[PASS] fused_fp8_linear_gemv M={M_t} N={N_t} K={K_t}: max_diff={diff_g:.6f}")

    xm = torch.randn(64, 4096, device=device, dtype=torch.bfloat16) * 0.5
    wm = torch.randn(6144, 4096, device=device, dtype=torch.bfloat16) * 0.1
    scm = (wm.float().abs().amax(dim=-1) / 240.0).clamp(min=1e-6).contiguous()
    w8m = (wm.float() / scm.unsqueeze(-1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz).contiguous()
    x8m, sxm = fused_dynamic_fp8_quant(xm)
    out_mm = torch._scaled_mm(x8m, w8m.t(), scale_a=sxm, scale_b=scm.view(1, -1), out_dtype=torch.bfloat16)
    ref_mm = ((x8m.float() * sxm) @ (w8m.float() * scm.unsqueeze(-1)).t()).bfloat16()
    diff_mm = (out_mm.float() - ref_mm.float()).abs().max().item()
    assert torch.allclose(out_mm.float(), ref_mm.float(), atol=5e-2, rtol=5e-2), f"scaled_mm diff={diff_mm}"
    print(f"[PASS] fused_dynamic_fp8_quant + _scaled_mm (64x6144x4096): max_diff={diff_mm:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="NousResearch/Meta-Llama-3-8B-Instruct")
    args = parser.parse_args()

    print(f"PyTorch: {torch.__version__}, Device: {torch.cuda.get_device_name(0)}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        use_kernels=False,
    )
    hf_model.eval()
    device = next(hf_model.parameters()).device

    verify_fused_kernels(device)

    fused_model = FusedLlamaModel.from_hf(hf_model, max_seq_len=16384, fp8_weights=False)
    fused_fp8_model = FusedLlamaModel.from_hf(hf_model, max_seq_len=16384, fp8_weights=True)
    print("\nLoaded FusedLlamaModel (BF16) & FusedLlamaModel (FP8 W8A16/W8A8).")

    # ------------------------------------------------------------------
    # Test 2: Real Prompt Greedy Generation & Prefill Logits Match
    # ------------------------------------------------------------------
    print("\n=== Test 2: Real Prompt Greedy Generation (HF SDPA vs FusedLlamaModel) ===")
    prompt = "Explain how FlashAttention reduces HBM memory bandwidth in modern GPUs in three concise sentences."
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        hf_logits = hf_model(**inputs, use_cache=False).logits
        gen_hf = hf_model.generate(
            **inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )

        kc_pre, vc_pre = fused_model.alloc_kv_caches(1, prompt_len + 64, torch.bfloat16, device)
        fused_logits = fused_model.forward_step(
            inputs["input_ids"], kc_pre, vc_pre, pos_offset=0, seq_kv_len=prompt_len
        )
        gen_fused = fused_model.generate_greedy(inputs["input_ids"], max_new_tokens=64)
        gen_fp8 = fused_fp8_model.generate_greedy(inputs["input_ids"], max_new_tokens=64)

    diff = (fused_logits.float() - hf_logits.float()).abs()
    tok_match = (gen_fused == gen_hf).sum().item()
    fp8_match = (gen_fp8 == gen_hf).sum().item()
    print(f"Prefill Logits max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}")
    print(f"Generated Token ID Exact Match (BF16): {tok_match}/{gen_hf.numel()} ({100.0*tok_match/gen_hf.numel():.1f}%)")
    print(f"Generated Token ID Exact Match (FP8):  {fp8_match}/{gen_hf.numel()} ({100.0*fp8_match/gen_hf.numel():.1f}%)")
    print(f"[HF SDPA]    {tokenizer.decode(gen_hf[0], skip_special_tokens=True)!r}")
    print(f"[FusedBF16]  {tokenizer.decode(gen_fused[0], skip_special_tokens=True)!r}")
    print(f"[FusedFP8]   {tokenizer.decode(gen_fp8[0], skip_special_tokens=True)!r}")

    # ------------------------------------------------------------------
    # Test 3: End-to-End Prefill (TTFT)
    # ------------------------------------------------------------------
    print("\n=== Test 3: End-to-End Llama-3-8B Prefill (TTFT) ===")
    with torch.inference_mode():
        for B, S in ((1, 2048), (1, 4096)):
            input_ids = torch.randint(100, 10000, (B, S), device=device, dtype=torch.long)
            kc, vc = fused_model.alloc_kv_caches(B, S, torch.bfloat16, device)
            ms_sdpa = bench_cuda_ms(lambda: hf_model(input_ids=input_ids, use_cache=False), warmup=3, iters=10)
            ms_fused = bench_cuda_ms(
                lambda: fused_model.forward_step(input_ids, kc, vc, pos_offset=0, seq_kv_len=S),
                warmup=3,
                iters=10,
            )
            ms_fp8_pre = bench_cuda_ms(
                lambda: fused_fp8_model.forward_step(input_ids, kc, vc, pos_offset=0, seq_kv_len=S),
                warmup=3,
                iters=10,
            )
            print(
                f"Prefill B={B} S={S}: "
                f"HF SDPA={ms_sdpa:.2f} ms ({B*S/(ms_sdpa/1e3):.0f} tok/s) | "
                f"FusedBF16={ms_fused:.2f} ms ({B*S/(ms_fused/1e3):.0f} tok/s, {ms_sdpa/ms_fused:.2f}x) | "
                f"FusedFP8={ms_fp8_pre:.2f} ms ({B*S/(ms_fp8_pre/1e3):.0f} tok/s, {ms_sdpa/ms_fp8_pre:.2f}x)"
            )
            del kc, vc
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Test 4: End-to-End Decode (Eager & HIP Graph, BF16 KV & FP8 KV)
    # ------------------------------------------------------------------
    print("\n=== Test 4: End-to-End Llama-3-8B Decode (HF SDPA vs FusedLlama) ===")
    num_layers = fused_model.num_layers
    H_kv = fused_model.num_heads_kv
    D = fused_model.head_dim

    with torch.inference_mode():
        for B, S_kv in ((1, 4096), (1, 8192), (8, 4096), (8, 8192)):
            torch.manual_seed(42)
            hf_cache = StaticCache(config=hf_model.config, max_cache_len=S_kv + 1)
            kc_bf, vc_bf = fused_model.alloc_kv_caches(B, S_kv + 1, torch.bfloat16, device)
            kc_fp8, vc_fp8 = fused_model.alloc_kv_caches(B, S_kv + 1, torch.float8_e4m3fnuz, device)
            k_scales, v_scales = [], []

            init_pos = torch.arange(S_kv, device=device, dtype=torch.long)
            for layer_idx in range(num_layers):
                k_init = torch.randn(B, H_kv, S_kv, D, device=device, dtype=torch.bfloat16) * 0.1
                v_init = torch.randn(B, H_kv, S_kv, D, device=device, dtype=torch.bfloat16) * 0.1
                hf_cache.update(k_init, v_init, layer_idx, cache_kwargs={"cache_position": init_pos})
                kc_bf[layer_idx][:, :, :S_kv, :].copy_(k_init)
                vc_bf[layer_idx][:, :, :S_kv, :].copy_(v_init)

                k_sc = max(k_init.abs().max().item() / 240.0, 0.05)
                v_sc = max(v_init.abs().max().item() / 240.0, 0.05)
                k_scales.append(k_sc)
                v_scales.append(v_sc)
                kc_fp8[layer_idx][:, :, :S_kv, :].copy_(
                    (k_init.float() / k_sc).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz)
                )
                vc_fp8[layer_idx][:, :, :S_kv, :].copy_(
                    (v_init.float() / v_sc).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz)
                )

            def _fixed_slot_hf(self, key_states, value_states, *args, **kwargs):
                self.keys[:, :, -1:, :].copy_(key_states)
                self.values[:, :, -1:, :].copy_(value_states)
                return self.keys, self.values

            for layer in hf_cache.layers:
                layer.update = types.MethodType(_fixed_slot_hf, layer)

            dec_ids = torch.randint(100, 10000, (B, 1), device=device, dtype=torch.long)
            cache_pos = torch.tensor([S_kv], device=device, dtype=torch.long)
            pos_ids = torch.full((B, 1), S_kv, device=device, dtype=torch.long)

            # Eager benchmarks
            ms_hf_eager = bench_cuda_ms(
                lambda: hf_model(
                    input_ids=dec_ids,
                    position_ids=pos_ids,
                    past_key_values=hf_cache,
                    cache_position=cache_pos,
                    use_cache=True,
                ),
                warmup=5,
                iters=30,
            )
            ms_fused_eager = bench_cuda_ms(
                lambda: fused_model.forward_step(dec_ids, kc_bf, vc_bf, S_kv, S_kv + 1),
                warmup=5,
                iters=30,
            )
            ms_fp8_eager = bench_cuda_ms(
                lambda: fused_fp8_model.forward_step(
                    dec_ids, kc_fp8, vc_fp8, S_kv, S_kv + 1, k_scales=k_scales, v_scales=v_scales
                ),
                warmup=5,
                iters=30,
            )

            # HIP Graph benchmarks
            def _capture_graph(fn):
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = fn()
                ms = bench_cuda_ms(lambda: g.replay(), warmup=10, iters=50)
                clone = out.detach().clone()
                del g
                torch.cuda.synchronize()
                return ms, clone

            ms_hf_g, logits_hf_g = _capture_graph(
                lambda: hf_model(
                    input_ids=dec_ids,
                    position_ids=pos_ids,
                    past_key_values=hf_cache,
                    cache_position=cache_pos,
                    use_cache=True,
                ).logits
            )
            ms_fused_bf_g, logits_bf_g = _capture_graph(
                lambda: fused_model.forward_step(dec_ids, kc_bf, vc_bf, S_kv, S_kv + 1)
            )
            ms_fused_fp8_g, logits_fp8_g = _capture_graph(
                lambda: fused_model.forward_step(
                    dec_ids, kc_fp8, vc_fp8, S_kv, S_kv + 1, k_scales=k_scales, v_scales=v_scales
                )
            )
            ms_w8_bfkv_g, logits_w8_bfkv_g = _capture_graph(
                lambda: fused_fp8_model.forward_step(dec_ids, kc_bf, vc_bf, S_kv, S_kv + 1)
            )
            ms_w8_fp8kv_g, logits_w8_fp8kv_g = _capture_graph(
                lambda: fused_fp8_model.forward_step(
                    dec_ids, kc_fp8, vc_fp8, S_kv, S_kv + 1, k_scales=k_scales, v_scales=v_scales
                )
            )

            diff_bf = (logits_bf_g.float() - logits_hf_g.float()).abs().max().item()
            top1_bf = (logits_bf_g.argmax(-1) == logits_hf_g.argmax(-1)).sum().item()
            diff_fp8 = (logits_fp8_g.float() - logits_hf_g.float()).abs().max().item()
            top1_fp8 = (logits_fp8_g.argmax(-1) == logits_hf_g.argmax(-1)).sum().item()
            top1_w8_bf = (logits_w8_bfkv_g.argmax(-1) == logits_hf_g.argmax(-1)).sum().item()
            top1_w8_fp8 = (logits_w8_fp8kv_g.argmax(-1) == logits_hf_g.argmax(-1)).sum().item()

            print(
                f"Eager     B={B} S_kv={S_kv}: "
                f"HF SDPA={ms_hf_eager:.2f} ms ({B/(ms_hf_eager/1e3):.1f} tok/s) | "
                f"FusedBF16={ms_fused_eager:.2f} ms ({B/(ms_fused_eager/1e3):.1f} tok/s, {ms_hf_eager/ms_fused_eager:.2f}x) | "
                f"FusedFP8={ms_fp8_eager:.2f} ms ({B/(ms_fp8_eager/1e3):.1f} tok/s, {ms_hf_eager/ms_fp8_eager:.2f}x)"
            )
            print(
                f"HIP Graph B={B} S_kv={S_kv}: "
                f"HF SDPA={ms_hf_g:.2f} ms ({B/(ms_hf_g/1e3):.1f} tok/s) | "
                f"FusedBF16={ms_fused_bf_g:.2f} ms ({B/(ms_fused_bf_g/1e3):.1f} tok/s, {ms_hf_g/ms_fused_bf_g:.2f}x, top1={top1_bf}/{B}, diff={diff_bf:.3f}) | "
                f"W8+BF16KV={ms_w8_bfkv_g:.2f} ms ({B/(ms_w8_bfkv_g/1e3):.1f} tok/s, {ms_hf_g/ms_w8_bfkv_g:.2f}x, top1={top1_w8_bf}/{B}) | "
                f"W8+FP8KV={ms_w8_fp8kv_g:.2f} ms ({B/(ms_w8_fp8kv_g/1e3):.1f} tok/s, {ms_hf_g/ms_w8_fp8kv_g:.2f}x, top1={top1_w8_fp8}/{B})"
            )
            del hf_cache, kc_bf, vc_bf, kc_fp8, vc_fp8
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
