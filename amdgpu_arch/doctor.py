"""Environment diagnostic and quick numerical self-test CLI (`amdgpu-arch-doctor`)."""

from __future__ import annotations

import platform
import sys

from amdgpu_arch.integrations import detect_device_target, register_transformers_attention


def run_doctor(run_kernel_check: bool = True) -> int:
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

    if run_kernel_check and spec is not None and spec.has_asm_fa2 and spec.has_asm_fd:
        import torch.nn.functional as F
        import pytorch_ext

        q = torch.randn(1, 32, 128, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
        ref = F.scaled_dot_product_attention(
            q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1), is_causal=True
        )
        out = pytorch_ext.flash_attention(q, k, v, causal=True)
        fa2_diff = (out - ref).abs().max().item()

        q_dec = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
        ref_dec = F.scaled_dot_product_attention(
            q_dec, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1)
        )
        out_dec = pytorch_ext.flash_decoding(q_dec, k, v)
        fd_diff = (out_dec - ref_dec).abs().max().item()
        print(f"FA2 Check    : max_diff={fa2_diff:.2e} ({'PASS' if fa2_diff < 2e-2 else 'FAIL'})")
        print(f"FD Check     : max_diff={fd_diff:.2e} ({'PASS' if fd_diff < 2e-2 else 'FAIL'})")
        if fa2_diff >= 2e-2 or fd_diff >= 2e-2:
            return 2

    return 0


def main() -> None:
    raise SystemExit(run_doctor())


if __name__ == "__main__":
    main()
