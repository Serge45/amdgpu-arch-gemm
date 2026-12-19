"""Environment diagnostic and quick numerical self-test CLI (`amdgpu-arch-doctor`)."""

from __future__ import annotations

import argparse
import platform
import sys

from amdgpu_arch.integrations import detect_device_target, register_transformers_attention


def run_doctor(run_kernel_check: bool = True, *, check_gfx12_asm_fa2: bool = False) -> int:
    """Print environment readiness and optionally run a quick kernel numerical check."""
    print(f"Python       : {sys.version.split()[0]} ({platform.machine()})")
    try:
        import torch
    except ImportError:
        print("PyTorch      : NOT INSTALLED")
        return 1

    print(f"PyTorch      : {torch.__version__}")
    hip_ver = getattr(torch.version, "hip", None)
    print(f"ROCm / HIP   : {hip_ver or 'N/A'}")
    cuda_ok = torch.cuda.is_available()
    print(f"GPU Available: {cuda_ok}")

    spec = None
    if cuda_ok:
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        arch_name = getattr(props, "gcnArchName", "unknown")
        spec = detect_device_target(dev)
        print(f"Device [0]   : {props.name} ({arch_name})")
    if spec is not None:
        print(
            f"Target Spec  : {spec.name} ({spec.family.name}, wave{spec.wavefront_size}, "
            f"fp8={spec.fp8_format}, asm_fa2={spec.has_asm_fa2}, asm_fd={spec.has_asm_fd})"
        )
        if spec.has_hip_fd or spec.has_hip_fa2 or spec.has_skinny_fp8_wmma:
            print(
                f"HIP Kernels  : flash_decode={spec.has_hip_fd}, "
                f"wmma_prefill={spec.has_hip_fa2}, skinny_fp8_wmma={spec.has_skinny_fp8_wmma}"
            )
    else:
        print("Target Spec  : unsupported / CPU")

    tf_ok = register_transformers_attention("amdgpu_arch")
    print(f"transformers : {'registered (amdgpu_arch)' if tf_ok else 'not available / skipped'}")

    if check_gfx12_asm_fa2 and (spec is None or spec.isa_dialect != "gfx12"):
        print("FA2 Check    : requires a gfx12 ROCm device")
        return 1
    if run_kernel_check and spec is not None:
        fa2 = spec.has_asm_fa2 or check_gfx12_asm_fa2
        fd = spec.has_asm_fd
        if fa2 or fd:
            return _check_attention(torch, fa2=fa2, fd=fd, gfx12=spec.isa_dialect == "gfx12")
    return 0


def _check_attention(torch, *, fa2, fd, gfx12):
    import torch.nn.functional as F
    import pytorch_ext

    k = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
    passed = True
    if fa2:
        q = torch.randn(1, 32, 128, 128, device="cuda", dtype=torch.bfloat16)
        if gfx12:
            from pytorch_ext.gfx12_fa2 import asm_flash_attention

            ref = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
            )
            out = asm_flash_attention(q, k, v, causal=True)
            threshold = 3e-3
        else:
            ref = F.scaled_dot_product_attention(
                q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1), is_causal=True
            )
            out = pytorch_ext.flash_attention(q, k, v, causal=True)
            threshold = 2e-2
        diff = (out - ref).abs().max().item()
        passed = diff <= threshold if gfx12 else diff < threshold
        print(f"FA2 Check    : max_diff={diff:.2e} ({'PASS' if passed else 'FAIL'})")
    if fd:
        q = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
        ref = F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1))
        diff = (pytorch_ext.flash_decoding(q, k, v) - ref).abs().max().item()
        ok = diff < 2e-2
        passed &= ok
        print(f"FD Check     : max_diff={diff:.2e} ({'PASS' if ok else 'FAIL'})")
    return 0 if passed else 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-gfx12-asm-fa2", action="store_true",
                        help="run the experimental gfx12 assembly FA2 check")
    args = parser.parse_args()
    raise SystemExit(run_doctor(check_gfx12_asm_fa2=args.check_gfx12_asm_fa2))


if __name__ == "__main__":
    main()
