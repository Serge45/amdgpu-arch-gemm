"""Benchmark warm BF16 SDPA prefill and autoregressive decode on gfx1201.

Run with PYTHONPATH=. python benchmarks/bench_gfx1201_llm.py --help.
Each JSON row describes one configuration, including failures such as OOM.
"""

import argparse
import gc
import getpass
import itertools
import json
import os
import statistics
import time

import torch

MODELS = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B")


def require_gfx1201():
    if not torch.cuda.is_available():
        raise RuntimeError("A ROCm GPU is required")
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx1201":
        raise RuntimeError(f"Expected gfx1201, got {props}")


def emit(**row):
    print(json.dumps(row), flush=True)


def timed_generation(forward, config, input_ids, gen_len):
    from transformers import StaticCache

    prompt_len = input_ids.size(1)
    cache = StaticCache(config=config, max_cache_len=prompt_len + gen_len)
    positions = torch.arange(prompt_len + gen_len, device=input_ids.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    logits = forward(input_ids, past_key_values=cache, cache_position=positions[:prompt_len],
                     use_cache=True, logits_to_keep=1).logits
    token = logits[:, -1].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    prefill = time.perf_counter() - start
    start = time.perf_counter()
    for pos in range(prompt_len, prompt_len + gen_len - 1):
        logits = forward(token, past_key_values=cache, cache_position=positions[pos:pos + 1],
                         use_cache=True, logits_to_keep=1).logits
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    return prefill * 1000, (gen_len - 1) * input_ids.size(0) / (time.perf_counter() - start)


@torch.inference_mode()
def benchmark(args):
    from transformers import AutoModelForCausalLM

    require_gfx1201()
    success = True
    for model_id in args.models:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
            ).eval()
        except Exception as error:
            emit(model=model_id, error=str(error), error_type=type(error).__name__)
            success = False
            gc.collect()
            torch.cuda.empty_cache()
            continue
        for backend, prompt_len, batch in itertools.product(args.backends, args.prompt_lens, args.batches):
            case = dict(model=model_id, backend=backend, batch_size=batch, prompt_len=prompt_len,
                        gen_len=args.gen_len)
            forward = model
            try:
                if backend == "inductor":
                    torch._dynamo.reset()
                    forward = torch.compile(model.forward, backend="inductor", fullgraph=True)
                rng = torch.Generator(device="cuda").manual_seed(2026)
                ids = torch.randint(100, model.config.vocab_size - 1024, (batch, prompt_len),
                                    generator=rng, device="cuda")
                timed_generation(forward, model.config, ids, args.gen_len)
                torch.cuda.reset_peak_memory_stats()
                runs = [timed_generation(forward, model.config, ids, args.gen_len)
                        for _ in range(args.repeats)]
                ttft, decode = zip(*runs)
                emit(**case, ttft_ms=statistics.median(ttft), decode_tok_s=statistics.median(decode),
                     peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)
            except Exception as error:
                success = False
                emit(**case, error=str(error), error_type=type(error).__name__)
            finally:
                del forward
                gc.collect()
                torch.cuda.empty_cache()
        del model
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
    return success


def main():
    # Docker can map a numeric UID without adding it to /etc/passwd.
    try:
        getpass.getuser()
    except KeyError:
        os.environ["USER"] = f"uid-{os.getuid()}"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--backends", nargs="+", choices=("eager", "inductor"),
                        default=("eager", "inductor"))
    parser.add_argument("--prompt-lens", nargs="+", type=int, default=(512, 2048))
    parser.add_argument("--batches", nargs="+", type=int, default=(1, 4))
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    if args.gen_len < 2 or args.repeats < 1 or min(*args.prompt_lens, *args.batches) < 1:
        parser.error("lengths and counts must be positive, with at least two generated tokens")
    if args.cache_only:
        from huggingface_hub import snapshot_download

        for model in args.models:
            snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "merges.txt",
                                                     "tokenizer.model", "*.jinja"])
            emit(model=model, cached=True)
    elif not benchmark(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
