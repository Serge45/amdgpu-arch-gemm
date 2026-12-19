"""Load generated Wave32 kernels with the HIP driver."""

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


def launch_assembly(assembly, name, target, device, grid, block, kernargs):
    from pytorch_ext.ops import get_cache_dir

    directory = Path(get_cache_dir()) / "gfx12"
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
    with torch.cuda.device(device):
        fn = get_kernel_function(str(binary), name, device.index)
        launch_kernel(fn, grid, block, kernargs, stream_ptr=torch.cuda.current_stream(device).cuda_stream)


def asm_gemm(a, b, *, scale_a=None, scale_b=None):
    """Run BF16 or OCP FP8 TN GEMM, returning an FP32 [M,N] tensor."""
    if (not a.is_cuda or a.device != b.device or a.ndim != 2 or b.ndim != 2 or
            not a.is_contiguous() or not b.is_contiguous() or a.shape[1] != b.shape[1] or
            a.dtype != b.dtype or a.dtype not in (torch.bfloat16, torch.float8_e4m3fn)):
        raise ValueError("expected contiguous BF16 or OCP FP8 matrices on the same ROCm GPU")
    target = get_target_spec(getattr(torch.cuda.get_device_properties(a.device), "gcnArchName", ""))
    if target is None or target.isa_dialect != "gfx12":
        raise ValueError("gfx12 asm_gemm requires an RDNA 4 GPU")
    m, k = a.shape
    n = b.shape[0]
    mode = "none"
    if scale_a is not None or scale_b is not None:
        if any(x is None or x.dtype != torch.float32 or not x.is_contiguous() or x.device != a.device
               for x in (scale_a, scale_b)):
            raise ValueError("expected two contiguous FP32 scales on the same GPU")
        sizes = (scale_a.numel(), scale_b.numel())
        if sizes == (1, 1):
            mode = "tensor"
        elif sizes == (m, n):
            mode = "row"
        else:
            raise ValueError("scales must both be scalar or hold one value per input row")
    kernel = Gfx12Gemm(m, n, k, "bf16" if a.dtype == torch.bfloat16 else "fp8", mode)
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    args = struct.pack("<6Q", a.data_ptr(), b.data_ptr(), out.data_ptr(),
                       scale_a.data_ptr() if scale_a is not None else 0,
                       scale_b.data_ptr() if scale_b is not None else 0, 0)
    launch_assembly(kernel.assembly(target), kernel.name, target, a.device, kernel.grid, kernel.block, args)
    return out
