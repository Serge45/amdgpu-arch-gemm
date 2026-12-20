"""Measure optimized LLM decode and profile the BF16 prefill attention share."""

import argparse
import gc
import json
import statistics
import time
from contextlib import nullcontext
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from bench_gfx1201_llm import MODELS, require_gfx1201


def input_ids(config, length):
    rng = torch.Generator(device="cuda").manual_seed(2026)
    return torch.randint(100, config.vocab_size - 1024, (1, length), generator=rng, device="cuda")


def decode(model, ids, gen_len, graph):
    capacity = ids.size(1) + gen_len
    cache = model.alloc_cache(1, max_len=capacity)
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = model(ids, past_key_values=cache, last_token_only=True)
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    prefill = time.perf_counter() - start
    capture = 0.0
    if graph:
        start = time.perf_counter()
        replay = model._capture_decode_step(token, cache)
        torch.cuda.synchronize()
        capture = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(gen_len - 1):
        logits = replay(token) if graph else model(token, past_key_values=cache).logits
        token = logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    return prefill * 1000, (gen_len - 1) / (time.perf_counter() - start), capture * 1000


def profile_prefill(model_id, lengths):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    calls = []

    def traced_sdpa(*args, **kwargs):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        result = original(*args, **kwargs)
        end.record()
        calls.append((begin, end))
        return result

    for length in lengths:
        ids = input_ids(model.config, length)
        try:
            model(ids, use_cache=False, logits_to_keep=1)
            torch.cuda.synchronize()
            profile = []
            ALL_ATTENTION_FUNCTIONS["sdpa"] = traced_sdpa
            try:
                for _ in range(3):
                    calls.clear()
                    start = time.perf_counter()
                    model(ids, use_cache=False, logits_to_keep=1)
                    torch.cuda.synchronize()
                    profile.append(((time.perf_counter() - start) * 1000,
                                    sum(begin.elapsed_time(end) for begin, end in calls)))
            finally:
                ALL_ATTENTION_FUNCTIONS["sdpa"] = original
            wall, attention = map(statistics.median, zip(*profile))
            print(json.dumps(dict(model=model_id, prompt_len=length, prefill_ms=wall,
                                  attention_ms=attention, attention_fraction=attention / wall)), flush=True)
        except torch.OutOfMemoryError as error:
            print(json.dumps(dict(model=model_id, prompt_len=length, error=str(error))), flush=True)
            torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    from amdgpu_arch import optimize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("decode", "profile"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--lengths", nargs="+", type=int, default=(512, 2048))
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--fp8-kv", action="store_true")
    parser.add_argument("--graph-mode", choices=("both", "eager", "graph"), default="both")
    parser.add_argument("--compare-asm-fp8", action="store_true",
                        help="alternate prefill with the FP8 ASM dispatch enabled and disabled")
    args = parser.parse_args()
    if args.gen_len < 2:
        parser.error("gen-len must be at least 2")
    require_gfx1201()
    graph_modes = {"both": (False, True), "eager": (False,), "graph": (True,)}
    torch.set_num_threads(min(torch.get_num_threads(), 16))
    for model_id in args.models:
        if args.mode == "profile":
            profile_prefill(model_id, args.lengths)
        else:
            hf = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
            ).eval()
            model = optimize(hf, fp8=True, fp8_kv=args.fp8_kv, device="cuda",
                             max_seq_len=max(args.lengths) + args.gen_len)
            del hf
            for length in args.lengths:
                ids = input_ids(model.config, length)
                for graph in graph_modes[args.graph_mode]:
                    if args.compare_asm_fp8:
                        from pytorch_ext import fused_ops

                        samples = [[], []]
                        for trial in range(4):
                            for enabled in ((0, 1) if trial % 2 == 0 else (1, 0)):
                                dispatch = nullcontext() if enabled else patch.object(
                                    fused_ops, "_use_gfx1201_asm_fp8_prefill", new=lambda *_: False
                                )
                                with dispatch:
                                    result = decode(model, ids, args.gen_len, graph)
                                if trial:
                                    samples[enabled].append(result)
                        for enabled, runs in enumerate(samples):
                            ttft, tok_s, capture_ms = map(statistics.median, zip(*runs))
                            print(json.dumps(dict(model=model_id, prompt_len=length, graph=graph,
                                                  asm_fp8_prefill=bool(enabled), fp8_kv=args.fp8_kv,
                                                  ttft_ms=ttft, decode_tok_s=tok_s,
                                                  graph_capture_ms=capture_ms)), flush=True)
                        continue
                    decode(model, ids, args.gen_len, graph)
                    torch.cuda.reset_peak_memory_stats()
                    runs = [decode(model, ids, args.gen_len, graph) for _ in range(3)]
                    ttft, tok_s, capture_ms = map(statistics.median, zip(*runs))
                    print(json.dumps(dict(model=model_id, prompt_len=length, graph=graph,
                                          fp8_kv=args.fp8_kv, ttft_ms=ttft, decode_tok_s=tok_s,
                                          graph_capture_ms=capture_ms,
                                          peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)), flush=True)
            del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
