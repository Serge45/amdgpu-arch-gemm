"""Measure ROCm scaled MM and the RDNA 4 skinny WMMA at decode shapes."""

import argparse
import json

import torch

from bench_gfx1201_decode import median_us
from bench_gfx1201_llm import require_gfx1201
from pytorch_ext.fused_ops import fused_fp8_skinny_wmma


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=range(1, 17))
    parser.add_argument("--splits", nargs="+", type=int, default=(1, 2, 4))
    args = parser.parse_args()
    require_gfx1201()
    for n, k in ((3584, 3584), (4608, 3584), (6144, 4096), (4096, 4096),
                 (4096, 12288), (3584, 18944), (24576, 4096), (37888, 3584), (151936, 4096)):
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        ws = torch.ones(n, device="cuda")
        for m in args.rows:
            x = torch.randn(m, k, device="cuda").to(w.dtype)
            xs = torch.ones(m, 1, device="cuda")
            scaled = median_us(lambda: torch._scaled_mm(x, w.T, scale_a=xs, scale_b=ws[None],
                                                         out_dtype=torch.bfloat16))
            kernels = {s: median_us(lambda: fused_fp8_skinny_wmma(x, xs, w, ws, s))
                       for s in args.splits}
            print(json.dumps(dict(m=m, n=n, k=k, scaled_mm_us=scaled, wmma_us=kernels)), flush=True)


if __name__ == "__main__":
    main()
