"""Compare native gfx12 FA2 and PyTorch SDPA on RX 9070 XT."""

import argparse
from contextlib import ExitStack
import gc
import json
import statistics
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from bench_gfx1201_decode import median_us
from bench_gfx1201_llm import MODELS, require_gfx1201
from pytorch_ext.gfx12_fa2 import asm_flash_attention


def bench_kernels(lengths, tiles):
    torch.manual_seed(2026)
    for heads, kv_heads, dim in ((28, 4, 128), (32, 8, 128), (32, 8, 64)):
        for length in lengths:
            q = torch.randn(1, heads, length, dim, dtype=torch.bfloat16, device="cuda")
            k, v = (torch.randn(1, kv_heads, length, dim, dtype=q.dtype, device=q.device) for _ in range(2))

            def sdpa():
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

            ref_us = median_us(sdpa)
            flops = 2 * heads * length * (length + 1) * dim
            expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float(),
                                                      is_causal=True, enable_gqa=True)
            for count in tiles:
                def native():
                    return asm_flash_attention(q, k, v, causal=True, key_tiles=count)

                error = (native() - expected).abs().max().item()
                elapsed = median_us(native)
                print(json.dumps(dict(heads=heads, kv_heads=kv_heads, dim=dim, length=length,
                                      key_tiles=count, asm_us=elapsed, sdpa_us=ref_us,
                                      asm_tflops=flops/elapsed/1e6, sdpa_tflops=flops/ref_us/1e6,
                                      max_abs_diff=error)), flush=True)
                if error > 3e-3:
                    raise AssertionError("native FA2 accuracy below threshold")


def bench_models(models, lengths, tiles):
    from transformers import AutoModelForCausalLM
    from amdgpu_arch import optimize
    from bench_gfx1201_inference import input_ids

    def native(q, k, v, **kwargs):
        return asm_flash_attention(q, k, v, key_tiles=tiles, **kwargs).to(q.dtype)

    torch.set_num_threads(min(torch.get_num_threads(), 16))
    for model_id in models:
        hf = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval()
        model = optimize(hf, fp8=True, fp8_kv=True, device="cuda", max_seq_len=max(lengths) + 128)
        del hf
        for length in lengths:
            ids = input_ids(model.config, length)
            for use_asm in (False, True):
                model._fused.has_asm_fa2 = use_asm
                durations = []
                first_tokens = []
                with ExitStack() as stack:
                    if use_asm:
                        stack.enter_context(patch("pytorch_ext.flash_attention", native))
                        stack.enter_context(patch("pytorch_ext.gfx12_fa2.prefer_asm_prefill", return_value=True))
                    for _ in range(4):
                        cache = model.alloc_cache(1, max_len=length + 128)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        out = model(ids, past_key_values=cache, last_token_only=True)
                        next_token = out.logits[:, -1].argmax(-1)
                        torch.cuda.synchronize()
                        durations.append((time.perf_counter() - start) * 1000)
                        first_tokens.append(next_token.item())
                        del cache, out
                print(json.dumps(dict(model=model_id, length=length, native=use_asm,
                                      ttft_ms=statistics.median(durations[1:]),
                                      first_token=first_tokens[1])), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=(1024, 2048, 4096))
    parser.add_argument("--key-tiles", nargs="+", type=int, choices=(1, 2, 4), default=(2, 4))
    parser.add_argument("--models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    require_gfx1201()
    if args.models:
        bench_models(args.models, args.lengths, args.key_tiles[0])
    else:
        bench_kernels(args.lengths, args.key_tiles)


if __name__ == "__main__":
    main()
