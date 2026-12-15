#!/usr/bin/env python3
"""
Unified MI300X HGEMM TN Multi-Tile Bundle & Mode-Aware Auto-Tuner.

Builds a multi-tile HGEMM TN bundle (256x224x64 DTVA, 256x128x64 DTVA, 128x128x64 std_sgl)
and optionally auto-tunes representative shapes across DP, Split-K (GSU), and Stream-K
modes, writing mode-aware entries (`<kernel>`, `<kernel>|sk`, `<kernel>|gsu=<G>`) into
the bundle TOML's `[dispatch]` table.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from typing import Dict, List, Optional, Tuple

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

try:
    import tomli_w  # type: ignore[import-not-found]
except ImportError:
    tomli_w = None  # type: ignore[assignment]


REPRESENTATIVE_SHAPES: List[Tuple[int, int, int]] = [
    # Aligned large
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    # Edge / Tail
    (2051, 2053, 2055),
    (4097, 4096, 4096),
    (4100, 4100, 4096),
    (4097, 4097, 4097),
    # Deep-K
    (1024, 1024, 8192),
    (2048, 2048, 8192),
]

BENCH_RE = re.compile(r"\[BATCH_BENCH\]\s+(\S+)\s+\|\s+([0-9.eE+-]+)\s+ms\s+\|\s+([0-9.eE+-]+)\s+Gflops")


def build_bundle(output_dir: str, bundle_name: str = "mi300x_hgemm_tn_bundle") -> Tuple[str, str]:
    from generator.atoms import MFMA_F32_16x16x16_F16
    from generator.config import DataType
    from generator.dsl import GemmKernel, GemmKernelBundle, LayoutType, Tensor
    from generator.scheduler import SchedulingPolicy
    from generator.target_spec import GFX942

    def make_dtva_kernel(name: str, m: int, n: int, wg: Tuple[int, int], wt: Tuple[int, int], wgm: int, wgm_xcc: int) -> GemmKernel:
        k = GemmKernel(name=name, target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(m, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(64, n), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(m, n), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
        ).set_transposes(trans_a=True, trans_b=False).set_tiling(
            block_tile=(m, n, 64),
            wave_group=wg,
            wave_tiling=wt,
        ).set_workgroup_mapping(wgm=wgm, wgm_xcc=wgm_xcc).bind_atoms(
            mma=MFMA_F32_16x16x16_F16()
        ).set_schedule(
            vmem_stages=1,
            single_buffer_lds=False,
            barrier_reduction=True,
            vector_ds_read=True,
            ds_read_b128=True,
            direct_to_vgpr_a=True,
            stagger_u=0,
            lds_pad_b=16,
            lds_block_size_per_pad_b=256,
            vwb=2,
            dtva_pgr2=True,
            scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
        )
        return k

    def make_std_sgl_kernel(name: str, m: int, n: int, wg: Tuple[int, int], wt: Tuple[int, int], wgm: int, wgm_xcc: int, disperse_reads: bool = False) -> GemmKernel:
        k = GemmKernel(name=name, target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(m, 64), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(64, n), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(m, n), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
        ).set_transposes(trans_a=True, trans_b=False).set_tiling(
            block_tile=(m, n, 64),
            wave_group=wg,
            wave_tiling=wt,
        ).set_workgroup_mapping(wgm=wgm, wgm_xcc=wgm_xcc).bind_atoms(
            mma=MFMA_F32_16x16x16_F16()
        ).set_schedule(
            vmem_stages=2,
            single_buffer_lds=True,
            barrier_reduction=False,
            vector_ds_read=True,
            ds_read_b128=True,
            direct_to_vgpr_a=False,
            disperse_reads=disperse_reads,
            lds_pad_a=8,
            lds_pad_b=8,
            scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
        )
        return k

    os.makedirs(output_dir, exist_ok=True)
    bundle = GemmKernelBundle(name=bundle_name, target=GFX942)
    bundle.add(make_dtva_kernel("hgemm_tn_256x224x64_dtva_wgm2_xcc8", 256, 224, (4, 1), (4, 14), wgm=2, wgm_xcc=8))
    bundle.add(make_dtva_kernel("hgemm_tn_256x224x64_dtva_wgm1_xcc1", 256, 224, (4, 1), (4, 14), wgm=1, wgm_xcc=1))
    bundle.add(make_dtva_kernel("hgemm_tn_256x128x64_dtva_wgm1_xcc1", 256, 128, (4, 1), (4, 8), wgm=1, wgm_xcc=1))
    bundle.add(make_dtva_kernel("hgemm_tn_128x128x64_dtva_wgm8_xcc1", 128, 128, (4, 1), (2, 8), wgm=8, wgm_xcc=1))
    bundle.add(make_std_sgl_kernel("hgemm_tn_256x128x64_std_sgl_disp", 256, 128, (2, 2), (8, 4), wgm=8, wgm_xcc=1, disperse_reads=True))
    bundle.add(make_std_sgl_kernel("hgemm_tn_128x128x64_std_sgl_nodisp", 128, 128, (2, 2), (4, 4), wgm=8, wgm_xcc=1, disperse_reads=False))

    ret = bundle.compile(output_dir)
    if ret != 0:
        raise RuntimeError(f"Bundle compilation failed with exit code {ret}")
    co_path = os.path.join(output_dir, f"{bundle_name}.co")
    toml_path = os.path.join(output_dir, f"{bundle_name}.toml")
    return co_path, toml_path


def _update_toml_dispatch(toml_path: str, dispatch_entries: Dict[str, str]) -> None:
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)
    merged = dict(data.get("dispatch", {}))
    merged.update(dispatch_entries)

    if tomli_w is not None:
        data["dispatch"] = merged
        with open(toml_path, "wb") as f:
            tomli_w.dump(data, f)
        return

    with open(toml_path, "r", encoding="utf-8") as f:
        text = f.read()
    # Remove any existing [dispatch] section up to next table header or EOF
    text = re.sub(r"(?ms)^\[dispatch\]\s*\n.*?(?=^\[|\Z)", "", text).rstrip()
    lines = [f'{k} = "{v}"' for k, v in merged.items()]
    new_text = text + "\n\n[dispatch]\n" + "\n".join(lines) + "\n"
    with open(toml_path, "w", encoding="utf-8") as f:
        f.write(new_text)


def run_runner(
    runner: str,
    co_path: str,
    toml_path: str,
    m: int,
    n: int,
    k: int,
    warmup: int,
    iters: int,
    extra_args: List[str],
    init_const: bool,
) -> List[Tuple[str, float, float]]:
    cmd = [runner, co_path, toml_path, str(m), str(n), str(k), str(warmup), str(iters), "0", "--all", "0"]
    if init_const:
        cmd.append("--init-const")
    cmd.extend(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    results: List[Tuple[str, float, float]] = []
    for line in proc.stdout.splitlines():
        match = BENCH_RE.search(line)
        if match:
            results.append((match.group(1), float(match.group(2)), float(match.group(3)) / 1000.0))
    return results


def tune_shapes(
    runner: str,
    co_path: str,
    toml_path: str,
    shapes: List[Tuple[int, int, int]],
    warmup: int,
    iters: int,
    init_const: bool,
) -> Dict[str, Tuple[str, str, float, float]]:
    dispatch_entries: Dict[str, str] = {}
    summary: Dict[str, Tuple[str, str, float, float]] = {}

    for m, n, k in shapes:
        key = f"{m}x{n}x{k}"
        modes: List[Tuple[str, str, List[str]]] = [
            ("DP", "", []),
            ("Stream-K", "|sk", ["--stream-k"]),
        ]
        if m * n <= 2048 * 2048 and k >= 4096:
            for gsu in (2, 4, 8):
                modes.append((f"Split-K={gsu}", f"|gsu={gsu}", ["--split-k", str(gsu)]))

        best_kernel: Optional[str] = None
        best_mode_label = ""
        best_suffix = ""
        best_ms = float("inf")
        best_tflops = 0.0

        for mode_label, suffix, extra in modes:
            for kname, ms, tflops in run_runner(runner, co_path, toml_path, m, n, k, warmup, iters, extra, init_const):
                if ms < best_ms:
                    best_ms = ms
                    best_tflops = tflops
                    best_kernel = kname
                    best_mode_label = mode_label
                    best_suffix = suffix

        if best_kernel is not None:
            dispatch_entries[key] = f"{best_kernel}{best_suffix}"
            summary[key] = (best_kernel, best_mode_label, best_ms, best_tflops)
            print(f"[TUNE] {key:18s} -> {best_kernel:36s} ({best_mode_label:10s}) | {best_ms:7.4f} ms | {best_tflops:6.2f} TFLOPS")

    _update_toml_dispatch(toml_path, dispatch_entries)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MI300X HGEMM TN Multi-Tile Bundle & Auto-Tuner")
    parser.add_argument("--output-dir", default="/tmp/mi300x_autotune", help="Directory for compiled .co and .toml")
    parser.add_argument("--bundle-name", default="mi300x_hgemm_tn_bundle", help="Bundle basename")
    parser.add_argument("--runner", default="./build/GeneratorRunner", help="Path to GeneratorRunner binary")
    parser.add_argument("--tune-only", action="store_true", help="Skip bundle compilation and use existing .co/.toml in --output-dir")
    parser.add_argument("--tune", action="store_true", help="Run auto-tuning across representative shapes and update [dispatch]")
    parser.add_argument("--init-const", action="store_true", help="Use const 0x3c init instead of random FP16")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = parser.parse_args()

    if args.tune_only:
        co_path = os.path.join(args.output_dir, f"{args.bundle_name}.co")
        toml_path = os.path.join(args.output_dir, f"{args.bundle_name}.toml")
        if not (os.path.exists(co_path) and os.path.exists(toml_path)):
            raise FileNotFoundError(f"Expected {co_path} and {toml_path} with --tune-only")
    else:
        co_path, toml_path = build_bundle(args.output_dir, args.bundle_name)
        print(f"[BUNDLE] Built {co_path} and {toml_path}")

    if args.tune:
        tune_shapes(args.runner, co_path, toml_path, REPRESENTATIVE_SHAPES, args.warmup, args.iters, args.init_const)
        print(f"[DISPATCH] Updated {toml_path}")


if __name__ == "__main__":
    main()
