"""Compare native BF16 and OCP KV decode against PyTorch SDPA on gfx1201."""

import argparse
import json
import statistics

import torch
import torch.nn.functional as F

from bench_gfx1201_llm import require_gfx1201
from pytorch_ext.fused_ops import hip_flash_decode


def median_us(fn):
    for _ in range(8):
        fn()
    samples = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(40):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 25)
    return statistics.median(samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=(4096, 8192, 16384))
    parser.add_argument("--batches", nargs="+", type=int, default=(1, 4))
    parser.add_argument("--splits", nargs="+", type=int, default=(0,))
    opts = parser.parse_args()
    require_gfx1201()
    for batch in opts.batches:
        q = torch.randn(batch, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
        for length in opts.lengths:
            k, v = (torch.randn(batch, 8, length, 128, device="cuda", dtype=q.dtype) for _ in range(2))
            k8, v8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
            sdpa = median_us(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True))
            for splits in opts.splits:
                bf16 = median_us(lambda: hip_flash_decode(q, k, v, num_splits=splits))
                fp8 = median_us(lambda: hip_flash_decode(q, k8, v8, num_splits=splits))
                print(json.dumps(dict(batch=batch, length=length, splits=splits,
                                      sdpa_us=sdpa, hip_bf16_us=bf16, hip_fp8_us=fp8,
                                      bf16_kv_bytes=(k.numel() + v.numel()) * k.element_size(),
                                      fp8_kv_bytes=(k8.numel() + v8.numel()) * k8.element_size())), flush=True)


if __name__ == "__main__":
    main()
