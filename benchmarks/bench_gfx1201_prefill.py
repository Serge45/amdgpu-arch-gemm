"""Compare RDNA 4 WMMA prefill with PyTorch's default SDPA."""

import argparse
import json

import torch
import torch.nn.functional as F

from bench_gfx1201_decode import median_us
from bench_gfx1201_llm import require_gfx1201
from pytorch_ext.fused_ops import wmma_flash_attention


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=(512, 2048, 4096))
    parser.add_argument("--fp32-reference", action="store_true")
    args = parser.parse_args()
    require_gfx1201()
    torch.manual_seed(1201)
    for nq, nk in ((28, 4), (32, 8)):
        for length in args.lengths:
            q, k, v = (torch.randn(1, h, length, 128, device="cuda", dtype=torch.bfloat16)
                       for h in (nq, nk, nk))
            kk, vv = (x.repeat_interleave(nq // nk, dim=1) for x in (k, v))
            reference = lambda: F.scaled_dot_product_attention(q, kk, vv, is_causal=True)
            grouped = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            native = lambda: wmma_flash_attention(q, k, v)
            actual = native().float()
            row = dict(q_heads=nq, kv_heads=nk, length=length,
                       sdpa_us=median_us(reference), sdpa_gqa_us=median_us(grouped), wmma_us=median_us(native),
                       max_abs_diff=(reference().float() - actual).abs().max().item(),
                       max_abs_diff_gqa=(grouped().float() - actual).abs().max().item())
            if args.fp32_reference:
                oracle = F.scaled_dot_product_attention(q.float(), kk.float(), vv.float(), is_causal=True)
                row["max_diff_fp32_rounded"] = (oracle.bfloat16().float() - actual).abs().max().item()
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
