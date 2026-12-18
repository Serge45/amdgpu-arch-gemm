"""Time OCP FP8 linear choices or compare Qwen greedy generation against BF16."""

import argparse
import gc
import statistics

import torch

from bench_gfx1201_llm import MODELS, emit, require_gfx1201
from pytorch_ext.fused_ops import fused_dynamic_fp8_quant, fused_fp8_linear_gemv
from pytorch_ext.llama_fused import _quantize_weight_fp8_per_channel


def median_us(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 50)
    return statistics.median(times)


def linear():
    dtype = torch.float8_e4m3fn
    for n, k in [(4608, 3584), (3584, 18944), (6144, 4096), (4096, 12288),
                 (24576, 4096), (151936, 4096)]:
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.01
        w8, s1, s2 = _quantize_weight_fp8_per_channel(w, 448, dtype)
        del w
        for m in range(1, 9):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            x8, xs = fused_dynamic_fp8_quant(x)

            def scaled_mm(data, scale):
                return torch._scaled_mm(data, w8.T, scale_a=scale, scale_b=s2,
                                        out_dtype=torch.bfloat16)

            row = dict(m=m, n=n, k=k, gemv_us=median_us(lambda: fused_fp8_linear_gemv(x, w8, s1)))
            row["gemv_prequant_us"] = median_us(
                lambda: fused_fp8_linear_gemv((x8.float() * xs).bfloat16(), w8, s1)
            )
            try:
                row["scaled_mm_us"] = median_us(lambda: scaled_mm(x8, xs))
                row["scaled_mm_with_quant_us"] = median_us(
                    lambda: scaled_mm(*fused_dynamic_fp8_quant(x))
                )
            except RuntimeError as error:
                row["scaled_mm_error"] = str(error)
            emit(**row)


def generation(model_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import amdgpu_arch

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompts = [
        "Write a Python function that adds two numbers.",
        "What causes the seasons on Earth? Answer in two sentences.",
    ]
    inputs = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    ) for prompt in prompts]
    ids = [tokenizer(prompt, return_tensors="pt").input_ids for prompt in inputs]
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    eos = model.generation_config.eos_token_id
    reference_device = "cuda"
    try:
        model.to("cuda")
        references = [model.generate(x.cuda(), do_sample=False, max_new_tokens=64).cpu()
                      for x in ids]
    except torch.OutOfMemoryError:
        reference_device = "cpu"
    finally:
        model.to("cpu")
        torch.cuda.empty_cache()
    if reference_device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 16))
        references = [model.generate(x, do_sample=False, max_new_tokens=64) for x in ids]

    torch.cuda.reset_peak_memory_stats()
    optimized = amdgpu_arch.optimize(model, fp8=True, device="cuda")
    del model
    gc.collect()
    matches = []
    for x, reference in zip(ids, references):
        actual = optimized.generate(x.cuda(), do_sample=False, max_new_tokens=64, eos_token_id=eos).cpu()
        prefix = x.size(1)
        expected_tokens = reference[0, prefix:].tolist()
        actual_tokens = actual[0, prefix:].tolist()
        matched = 0
        for expected, observed in zip(expected_tokens, actual_tokens):
            if expected != observed:
                break
            matched += 1
        matches.append(expected_tokens == actual_tokens)
        emit(model=model_id, reference_device=reference_device, exact_match=matches[-1], matching_prefix_tokens=matched,
             bf16_tokens=len(expected_tokens), fp8_tokens=len(actual_tokens),
             bf16_text=tokenizer.decode(expected_tokens), fp8_text=tokenizer.decode(actual_tokens))
    peak = torch.cuda.max_memory_allocated() / 1e9
    emit(model=model_id, peak_vram_gb=peak, passed=all(matches) and peak < 11)
    return all(matches) and peak < 11


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("linear", "generation"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    require_gfx1201()
    with torch.inference_mode():
        if args.mode == "linear":
            linear()
        else:
            if not all([generation(model_id) for model_id in args.models]):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
