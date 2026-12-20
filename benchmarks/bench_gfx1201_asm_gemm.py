"""Benchmark native gfx12 BF16 and OCP FP8 TN GEMM on RX 9070 XT."""

import argparse
import json
import statistics

import torch
from torch.nn.functional import cosine_similarity

from bench_gfx1201_llm import require_gfx1201
from pytorch_ext.gfx12_asm import asm_gemm


def alternating_us(native, reference):
    for _ in range(4):
        native()
        reference()
    samples = [[], []]
    for trial in range(7):
        for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
            fn = (native, reference)[index]
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            for _ in range(12):
                fn()
            end.record()
            end.synchronize()
            samples[index].append(begin.elapsed_time(end) * 1000 / 12)
    return [statistics.median(group) for group in samples]


def benchmark(a, b, mode, output):
    m, k = a.shape
    n = b.shape[0]
    kwargs = {}
    if a.dtype == torch.bfloat16:
        def reference():
            return a @ b.T
    else:
        sa = torch.linspace(.25, 1.0, m if mode == "row" else 1, device=a.device)
        sb = torch.linspace(.25, 1.0, n if mode == "row" else 1, device=a.device)
        # Scaled MM uses [M,1] / [1,N] for row-channel scaling.
        kwargs = dict(scale_a=sa[:, None], scale_b=sb[None, :], out_dtype=output)

        def reference():
            return torch._scaled_mm(a, b.T, scale_a=kwargs["scale_a"], scale_b=kwargs["scale_b"],
                                    out_dtype=torch.bfloat16)

    def native():
        return asm_gemm(a, b, **kwargs)

    ref, out = reference().float(), native()
    diff = (ref - out).abs().max().item()
    cosine = cosine_similarity(ref.flatten(), out.float().flatten(), dim=0).item()
    if not cosine > .9999 or not torch.isfinite(out).all().item():
        raise AssertionError(f"GEMM accuracy failed for {(m,n,k)}: {cosine=}, {diff=}")
    # Sample several rows across the full N dimension against a dequantized FP32 reference.
    indices = torch.arange(0, m, max(1, m // 8), device=a.device)
    indices = torch.cat((indices, indices.new_tensor([m - 1])))
    sampled = a.float()[indices] @ b.float().T
    if kwargs:
        sampled = sampled * (sa[indices, None] if mode == "row" else sa) * sb
    fp32_diff = (sampled - out[indices]).abs().max().item()
    fp32_cos = cosine_similarity(sampled.flatten(), out[indices].float().flatten(), dim=0).item()
    if not fp32_cos > .9999:
        raise AssertionError(f"FP32 reference accuracy failed for {(m,n,k)}: {fp32_cos=}")
    native_us, ref_us = alternating_us(native, reference)
    print(json.dumps(dict(m=m, n=n, k=k, dtype=str(a.dtype), output=str(out.dtype), scale=mode,
                          cosine=cosine, max_abs_diff=diff, fp32_max_abs_diff=fp32_diff,
                          fp32_cosine=fp32_cos, asm_us=native_us, reference_us=ref_us,
                          asm_tflops=2*m*n*k/native_us/1e6,
                          reference_tflops=2*m*n*k/ref_us/1e6)), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--shapes", nargs="+", default=("3584x4608", "3584x18944", "18944x3584",
                        "4096x6144", "4096x24576", "12288x4096", "4096x4096",
                        "3584x3584", "3200x3136", "4096x8192"), help="KxN")
    parser.add_argument("--dtype", choices=("bf16", "fp8", "both"), default="fp8")
    parser.add_argument("--output", choices=("fp32", "bf16", "both"), default="bf16")
    parser.add_argument("--scales", choices=("tensor", "row", "both"), default="row")
    args = parser.parse_args()
    require_gfx1201()
    torch.manual_seed(204)
    dtypes = {"bf16": (torch.bfloat16,), "fp8": (torch.float8_e4m3fn,),
              "both": (torch.bfloat16, torch.float8_e4m3fn)}[args.dtype]
    outputs = {"bf16": (torch.bfloat16,), "fp32": (torch.float32,),
               "both": (torch.float32, torch.bfloat16)}[args.output]
    scales = ("tensor", "row") if args.scales == "both" else (args.scales,)
    for shape in args.shapes:
        k, n = map(int, shape.split("x"))
        for dtype in dtypes:
            rows_to_test = args.rows or ((128, 512, 2048, 4096) if dtype == torch.bfloat16
                                        else (128, 256, 512, 513, 1024, 1500, 2048, 4096))
            for m in rows_to_test:
                a, b = [(torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) / 4).to(dtype)
                        for rows in (m, n)]
                if dtype == torch.bfloat16:
                    benchmark(a, b, "none", torch.float32)
                else:
                    for mode in scales:
                        for output in outputs:
                            benchmark(a, b, mode, output)


if __name__ == "__main__":
    main()
