"""Run the 14B Qwen AWQ checkpoint on a 16 GB gfx1201."""

import argparse
import json
import time

import torch
from transformers import AutoTokenizer

from bench_gfx1201_llm import require_gfx1201
from pytorch_ext.w4a16 import load_awq_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    parser.add_argument("--gen-len", type=int, default=64)
    args = parser.parse_args()
    require_gfx1201()
    torch.cuda.reset_peak_memory_stats()
    model = load_awq_model(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    messages = [{"role": "user", "content": "What is the capital of Taiwan? Answer in one sentence."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = model.generate(**inputs, max_new_tokens=args.gen_len, do_sample=False)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    tokens = result[0, inputs.input_ids.shape[-1]:]
    print(json.dumps(dict(model=args.model, output_tokens=tokens.numel(), seconds=duration,
                          peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                          text=tokenizer.decode(tokens, skip_special_tokens=True)), ensure_ascii=False))


if __name__ == "__main__":
    main()
