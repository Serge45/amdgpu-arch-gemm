"""Load generated Wave32 kernels with the HIP driver."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import torch

from generator.gfx12_gemm import Gfx12Gemm
from generator.isa import DEFAULT_CLANG_PATH
from generator.target_spec import get_target_spec
from pytorch_ext.hip_driver import get_kernel_function, launch_kernel


@lru_cache(maxsize=256)
def _get_code_object(assembly, name, target, cache_dir):
    directory = Path(cache_dir) / "gfx12"
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(assembly.encode()).hexdigest()[:20]
    binary = directory / f"{name}-{digest}.co"
    if not binary.is_file():
        with tempfile.TemporaryDirectory(dir=directory) as work:
            source = Path(work) / f"{name}.s"
            result = source.with_suffix(".co")
            source.write_text(assembly)
            subprocess.run(
                [DEFAULT_CLANG_PATH, "-x", "assembler", "-target", "amdgcn-amd-amdhsa",
                 f"-mcpu={target.name}", "-mno-wavefrontsize64", str(source), "-o", str(result)],
                check=True, capture_output=True, text=True,
            )
            os.replace(result, binary)
    return str(binary)


def launch_assembly(assembly, name, target, device, grid, block, kernargs):
    from pytorch_ext.ops import get_cache_dir

    binary = _get_code_object(assembly, name, target, get_cache_dir())
    with torch.cuda.device(device):
        fn = get_kernel_function(binary, name, device.index)
        launch_kernel(fn, grid, block, kernargs, stream_ptr=torch.cuda.current_stream(device).cuda_stream)


def asm_gemm(a, b, *, scale_a=None, scale_b=None, out_dtype=torch.float32):
    """Run BF16 or OCP FP8 TN GEMM, returning FP32 or BF16 for FP8 inputs."""
    if (not a.is_cuda or a.device != b.device or a.ndim != 2 or b.ndim != 2 or
            not a.is_contiguous() or not b.is_contiguous() or a.shape[1] != b.shape[1] or
            a.dtype != b.dtype or a.dtype not in (torch.bfloat16, torch.float8_e4m3fn)):
        raise ValueError("expected contiguous BF16 or OCP FP8 matrices on the same ROCm GPU")
    target = get_target_spec(getattr(torch.cuda.get_device_properties(a.device), "gcnArchName", ""))
    if target is None or target.isa_dialect != "gfx12":
        raise ValueError("gfx12 asm_gemm requires an RDNA 4 GPU")
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected FP32 or BF16 output")
    m, k = a.shape
    n = b.shape[0]
    mode = "none"
    if scale_a is not None or scale_b is not None:
        if any(x is None or x.dtype != torch.float32 or not x.is_contiguous() or x.device != a.device
               for x in (scale_a, scale_b)):
            raise ValueError("expected two contiguous FP32 scales on the same GPU")
        sizes = (scale_a.numel(), scale_b.numel())
        if sizes[0] not in (1, m) or sizes[1] not in (1, n):
            raise ValueError("scales must be scalar or match the corresponding row count")
        modes = {(False, False): "tensor", (True, True): "row",
                 (True, False): "a_row", (False, True): "b_channel"}
        mode = modes[(sizes[0] != 1, sizes[1] != 1)]
    kernel = Gfx12Gemm(m, n, k, "bf16" if a.dtype == torch.bfloat16 else "fp8", mode,
                      "bf16" if out_dtype == torch.bfloat16 else "fp32")
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    args = struct.pack("<5QII", a.data_ptr(), b.data_ptr(), out.data_ptr(),
                       scale_a.data_ptr() if scale_a is not None else 0,
                       scale_b.data_ptr() if scale_b is not None else 0,
                       m if kernel.runtime_m else 0, 0)
    launch_assembly(kernel.assembly(target), kernel.name, target, a.device, kernel.grid, kernel.block, args)
    return out
