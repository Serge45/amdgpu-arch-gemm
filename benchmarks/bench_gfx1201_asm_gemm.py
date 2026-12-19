"""Benchmark native gfx12 BF16 and OCP FP8 TN GEMM on RX 9070 XT."""

import argparse
import json

import torch
from torch.nn.functional import cosine_similarity

from bench_gfx1201_decode import median_us
from bench_gfx1201_llm import require_gfx1201
from pytorch_ext.gfx12_asm import asm_gemm


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=(16, 64, 512, 2048, 4096))
    parser.add_argument("--shapes", nargs="+", default=("3584x4608", "4096x6144", "4096x4096"),
                        help="KxN matrix shapes")
    parser.add_argument("--dtype", choices=("bf16", "fp8", "both"), default="both")
    args = parser.parse_args()
    require_gfx1201()
    torch.manual_seed(204)
    dtypes = {"bf16": (torch.bfloat16,), "fp8": (torch.float8_e4m3fn,),
              "both": (torch.bfloat16, torch.float8_e4m3fn)}[args.dtype]
    for shape in args.shapes:
        k, n = map(int, shape.split("x"))
        for m in args.rows:
            for dtype in dtypes:
                a = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4).to(dtype)
                b = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 4).to(dtype)
                kwargs = {}
                if dtype == torch.bfloat16:
                    def reference():
                        return a @ b.T
                else:
                    scale = torch.ones(1, device="cuda")
                    kwargs = dict(scale_a=scale, scale_b=scale)

                    def reference():
                        return torch._scaled_mm(a, b.T, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)

                def native():
                    return asm_gemm(a, b, **kwargs)

                ref, out = reference().float(), native()
                torch.cuda.synchronize()
                diff = (ref - out).abs().max().item()
                cosine = cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
                native_us, ref_us = median_us(native), median_us(reference)
                print(json.dumps(dict(m=m, n=n, k=k, dtype=str(dtype), cosine=cosine,
                                      max_abs_diff=diff, asm_us=native_us, reference_us=ref_us,
                                      asm_tflops=2*m*n*k/native_us/1e6,
                                      reference_tflops=2*m*n*k/ref_us/1e6)), flush=True)
                if cosine <= 0.999:
                    raise AssertionError("GEMM cosine similarity below threshold")


if __name__ == "__main__":
    main()
