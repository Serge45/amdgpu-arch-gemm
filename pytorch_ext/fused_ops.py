"""JIT hipcc loader and Python wrappers for fused Llama HIP kernels."""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Optional

from pytorch_ext.ops import get_cache_dir

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

_FUSED_LOADED = False


def _ensure_fused_loaded() -> None:
    global _FUSED_LOADED
    if _FUSED_LOADED:
        return
    if torch is None:
        raise RuntimeError("PyTorch is required for amdgpu_arch_fused ops")

    from amdgpu_arch.integrations import detect_device_target

    spec = detect_device_target()
    arch = spec.name if spec is not None else "gfx942"
    fp8_fnuz_mode = 1 if (spec is None or spec.fp8_format == "fnuz") else 0
    fp8_mfma_mode = 1 if (spec is None or spec.has_skinny_fp8_mfma) else 0
    fp8_wmma_mode = int(spec is not None and spec.has_skinny_fp8_wmma)
    wave_size_mode = spec.wavefront_size if spec is not None else 64

    csrc_dir = os.path.join(os.path.dirname(__file__), "csrc")
    sources = [os.path.join(csrc_dir, "fused_llama_kernels.hip")]
    if spec is not None and spec.has_hip_fd:
        sources.append(os.path.join(csrc_dir, "flash_decoding_hip.hip"))
    if fp8_wmma_mode:
        sources.append(os.path.join(csrc_dir, "skinny_wmma_hip.hip"))
    if spec is not None and spec.has_hip_fa2:
        sources.append(os.path.join(csrc_dir, "flash_attn_wmma_hip.hip"))
    if arch in ("gfx1200", "gfx1201"):
        sources.append(os.path.join(csrc_dir, "w4a16_hip.hip"))
    traits_hdr = os.path.join(csrc_dir, "arch_traits.cuh")
    out_dir = os.path.join(get_cache_dir(), "cpp_ext")
    os.makedirs(out_dir, exist_ok=True)
    so_path = os.path.join(out_dir, f"amdgpu_arch_fused_ops_{arch}.so")

    src_mtime = max(
        *(os.path.getmtime(path) for path in sources),
        os.path.getmtime(traits_hdr) if os.path.isfile(traits_hdr) else 0.0,
    )
    need_build = (not os.path.isfile(so_path)) or (src_mtime > os.path.getmtime(so_path))
    if need_build:
        import sysconfig
        from torch.utils.cpp_extension import include_paths

        torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        cmd = [
            "/opt/rocm/bin/hipcc",
            "-shared",
            "-fPIC",
            "-O3",
            f"--offload-arch={arch}",
            f"-DAMDGPU_ARCH_FP8_FNUZ_MODE={fp8_fnuz_mode}",
            f"-DAMDGPU_ARCH_HAS_FP8_MFMA_MODE={fp8_mfma_mode}",
            f"-DAMDGPU_ARCH_HAS_FP8_WMMA_MODE={fp8_wmma_mode}",
            f"-DAMDGPU_ARCH_WAVE_SIZE_MODE={wave_size_mode}",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            "-I",
            csrc_dir,
            "-I",
            sysconfig.get_path("include"),
        ]
        for inc in include_paths():
            cmd.extend(["-I", inc])
        cmd.extend(
            [
                *sources,
                f"-L{torch_lib_dir}",
                "-lc10",
                "-lc10_hip",
                "-ltorch",
                "-ltorch_cpu",
                "-ltorch_hip",
                f"-Wl,-rpath,{torch_lib_dir}",
            ]
        )
        with tempfile.TemporaryDirectory(prefix="fused-", dir=out_dir) as build_dir:
            artifact = os.path.join(build_dir, "ops.so")
            res = subprocess.run(cmd + ["-o", artifact], capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"hipcc failed compiling fused HIP ops:\n{res.stderr}")
            os.replace(artifact, so_path)

    torch.ops.load_library(so_path)
    _FUSED_LOADED = True


def fused_rmsnorm(
    x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-5, weight_offset: float = 0.0
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.rmsnorm(x, weight, eps, weight_offset)


def fused_add_rmsnorm(
    x: "torch.Tensor",
    residual: "torch.Tensor",
    weight: "torch.Tensor",
    eps: float = 1e-5,
    weight_offset: float = 0.0,
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.add_rmsnorm(x, residual, weight, eps, weight_offset)


def fused_swiglu(gate_up: "torch.Tensor") -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.swiglu(gate_up)


def fused_geglu(gate_up: "torch.Tensor") -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.geglu(gate_up)


def fused_rope_kv_write(
    qkv: "torch.Tensor",
    cos: "torch.Tensor",
    sin: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    pos_offset: int,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    qkv_bias: Optional["torch.Tensor"] = None,
    q_norm_w: Optional["torch.Tensor"] = None,
    k_norm_w: Optional["torch.Tensor"] = None,
    qk_norm_eps: float = 1e-6,
    qk_norm_weight_offset: float = 0.0,
    decode_length: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.rope_kv_write(
        qkv,
        cos,
        sin,
        k_cache,
        v_cache,
        pos_offset,
        num_heads_q,
        num_heads_kv,
        head_dim,
        k_scale,
        v_scale,
        qkv_bias,
        q_norm_w,
        k_norm_w,
        qk_norm_eps,
        qk_norm_weight_offset,
        decode_length,
    )


def fused_fp8_linear_gemv(
    x: "torch.Tensor", w_fp8: "torch.Tensor", w_scale: "torch.Tensor"
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.fp8_linear_gemv(x, w_fp8, w_scale)


def fused_dynamic_fp8_quant(x: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.dynamic_fp8_quant(x)


def fused_rmsnorm_fp8_quant(
    x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-5, weight_offset: float = 0.0
) -> tuple["torch.Tensor", "torch.Tensor"]:
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.rmsnorm_fp8_quant(x, weight, eps, weight_offset)


def fused_add_rmsnorm_fp8_quant(
    x: "torch.Tensor",
    residual: "torch.Tensor",
    weight: "torch.Tensor",
    eps: float = 1e-5,
    weight_offset: float = 0.0,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.add_rmsnorm_fp8_quant(x, residual, weight, eps, weight_offset)


def fused_swiglu_fp8_quant(gate_up: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.swiglu_fp8_quant(gate_up)


def fused_geglu_fp8_quant(gate_up: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.geglu_fp8_quant(gate_up)


def fused_fp8_gemm_skinny(
    x_fp8: "torch.Tensor",
    x_scale: "torch.Tensor",
    w_fp8: "torch.Tensor",
    w_scale_1d: "torch.Tensor",
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.fp8_gemm_skinny(x_fp8, x_scale, w_fp8, w_scale_1d)


def fused_fp8_gemm_skinny_splitk(
    x_fp8: "torch.Tensor",
    x_scale: "torch.Tensor",
    w_fp8: "torch.Tensor",
    w_scale_1d: "torch.Tensor",
    split_k: int = 4,
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.fp8_gemm_skinny_splitk(
        x_fp8, x_scale, w_fp8, w_scale_1d, split_k
    )


def fused_splitk_reduce_add_rmsnorm_fp8_quant(
    partials: "torch.Tensor",
    residual: "torch.Tensor",
    weight: "torch.Tensor",
    eps: float = 1e-5,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.splitk_reduce_add_rmsnorm_fp8_quant(
        partials, residual, weight, eps
    )


def fused_splitk_reduce_add_rmsnorm(
    partials: "torch.Tensor",
    residual: "torch.Tensor",
    weight: "torch.Tensor",
    eps: float = 1e-5,
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.splitk_reduce_add_rmsnorm(
        partials, residual, weight, eps
    )


def fused_fp8_gemm_skinny_2n(
    x_fp8: "torch.Tensor",
    x_scale: "torch.Tensor",
    w_fp8: "torch.Tensor",
    w_scale_1d: "torch.Tensor",
) -> "torch.Tensor":
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.fp8_gemm_skinny_2n(x_fp8, x_scale, w_fp8, w_scale_1d)


def fused_bhsd_transpose_fp8_quant(x: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.bhsd_transpose_fp8_quant(x)



# (N, K) shapes measured on gfx1201 with OCP FP8 row scales.
_WMMA_SPLITS = {
    (3584, 3584): 4,
    (4608, 3584): 2,
    (6144, 4096): 1,
    (4096, 12288): 2,
    (3584, 18944): 4,
}


def skinny_wmma_splits(m: int, n: int, k: int) -> int:
    return _WMMA_SPLITS.get((n, k), 0) if 1 <= m <= 8 else 0


def _use_gfx1201_asm_fp8_prefill(m: int, n: int, k: int) -> bool:
    # The 128x128x128 kernel wins on the measured large projections from
    # 512 rows onward. Keep the projection dimensions within the range
    # supported by the tile's signed global instruction offsets.
    return (m >= 512 and min(n, k) >= 3072 and max(n, k) <= 32768 and n % 128 == k % 128 == 0
            and max(m * k * 2, n * k * 2, m * n * 4) < 2**32)


def fused_fp8_linear_prequant(
    x_fp8: "torch.Tensor",
    x_scale: "torch.Tensor",
    w_fp8: "torch.Tensor",
    w_scale_1d: "torch.Tensor",
    w_scale_1xN: "torch.Tensor",
    out_prefix_shape: tuple[int, ...],
) -> "torch.Tensor":
    """FP8 linear layer from pre-quantized FP8 activation [M, K]."""
    from amdgpu_arch.integrations import detect_device_target

    spec = detect_device_target(x_fp8.device)
    M, K = x_fp8.shape
    N = w_fp8.shape[0]
    if spec is not None and spec.has_skinny_fp8_wmma and (splits := skinny_wmma_splits(M, N, K)):
        out = fused_fp8_skinny_wmma(x_fp8, x_scale, w_fp8, w_scale_1d, splits)
        return out.view(*out_prefix_shape, N)
    # On gfx1201 this QKV shape benefits from GEMV even after dequantizing
    # its already-quantized activation. Other prequantized shapes use scaled MM.
    if (M, N, K) == (1, 6144, 4096) and spec is not None and spec.name == "gfx1201":
        activation = (x_fp8.float() * x_scale).bfloat16()
        out = fused_fp8_linear_gemv(activation, w_fp8, w_scale_1d)
        return out.view(*out_prefix_shape, N)
    if spec is not None and spec.has_skinny_fp8_mfma and M <= 16 and K <= 4096 and (K % 256 == 0):
        if N <= 8192 and (N % 16 == 0):
            out = fused_fp8_gemm_skinny(x_fp8, x_scale, w_fp8, w_scale_1d)
            return out.view(*out_prefix_shape, N)
        if N <= 32768 and (N % 32 == 0):
            out = fused_fp8_gemm_skinny_2n(x_fp8, x_scale, w_fp8, w_scale_1d)
            return out.view(*out_prefix_shape, N)
    if (spec is not None and spec.name == "gfx1201"
            and _use_gfx1201_asm_fp8_prefill(M, N, K)
            and x_fp8.dtype == w_fp8.dtype == torch.float8_e4m3fn
            and x_scale.dtype == w_scale_1d.dtype == torch.float32
            and x_scale.numel() == M and w_scale_1d.numel() == N
            and all(t.is_contiguous() for t in (x_fp8, w_fp8, x_scale, w_scale_1d))):
        from pytorch_ext.gfx12_asm import asm_gemm

        out = asm_gemm(x_fp8, w_fp8, scale_a=x_scale, scale_b=w_scale_1d, out_dtype=torch.bfloat16)
        return out.view(*out_prefix_shape, N)
    out = torch._scaled_mm(
        x_fp8,
        w_fp8.t(),
        scale_a=x_scale,
        scale_b=w_scale_1xN,
        out_dtype=torch.bfloat16,
    )
    return out.view(*out_prefix_shape, N)


def fused_fp8_linear(
    x: "torch.Tensor",
    w_fp8: "torch.Tensor",
    w_scale_1d: "torch.Tensor",
    w_scale_1xN: "torch.Tensor",
) -> "torch.Tensor":
    """FP8 linear layer with a dispatch based on activation and weight shape."""
    from amdgpu_arch.integrations import detect_device_target

    K = x.shape[-1]
    M = x.numel() // K
    N = w_fp8.shape[0]
    # Measured against dynamic quantization followed by scaled MM on gfx1201.
    if K == 4096 and (N == 6144 and M in (1, 2) or N == 24576 and M == 1):
        spec = detect_device_target(x.device)
        if spec is not None and spec.name == "gfx1201":
            return fused_fp8_linear_gemv(x, w_fp8, w_scale_1d)
    x_2d = x.view(M, K)
    x_fp8, x_scale = fused_dynamic_fp8_quant(x_2d)
    return fused_fp8_linear_prequant(
        x_fp8, x_scale, w_fp8, w_scale_1d, w_scale_1xN, tuple(x.shape[:-1])
    )


def hip_flash_decode(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    *,
    table: Optional["torch.Tensor"] = None,
    lengths: Optional["torch.Tensor"] = None,
    length: int = -1,
    num_splits: int = 0,
    window_size: int = 0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    scale: float = 0.0,
    softcap: float = 0.0,
) -> "torch.Tensor":
    """Split-KV decode using contiguous or paged caches on RDNA 4."""
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.flash_decode(
        q, k, v, table, lengths, length, num_splits, window_size, k_scale, v_scale, scale, softcap
    )


def fused_fp8_skinny_wmma(
    x: "torch.Tensor",
    x_scale: "torch.Tensor",
    w: "torch.Tensor",
    w_scale: "torch.Tensor",
    split_k: int = 1,
    *,
    return_partials: bool = False,
) -> "torch.Tensor":
    """Multiply OCP FP8 matrices with row scales using RDNA 4 WMMA."""
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.fp8_skinny_wmma(x, x_scale, w, w_scale, split_k, return_partials)


def wmma_flash_attention(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    *,
    causal: bool = True,
    window_size: int = 0,
    causal_offset: int = 0,
    softcap: float = 0.0,
    scale: float = 0.0,
) -> "torch.Tensor":
    """Run the RDNA 4 BF16 WMMA tiled prefill kernel."""
    from amdgpu_arch.integrations import detect_device_target

    spec = detect_device_target(q.device)
    if spec is None or not spec.has_hip_fa2:
        raise ValueError("WMMA prefill requires an RDNA 4 GPU")
    _ensure_fused_loaded()
    return torch.ops.amdgpu_arch_fused.flash_prefill(
        q, k, v, causal, window_size, causal_offset, softcap, scale
    )
