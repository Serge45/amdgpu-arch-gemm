"""Lightweight ctypes wrapper around libamdhip64.so for launching .co kernels."""

from __future__ import annotations

import ctypes
from typing import Dict, Tuple

# Verified against /opt/rocm/include/hip/hip_runtime_api.h
HIP_LAUNCH_PARAM_BUFFER_POINTER = ctypes.c_void_p(0x01)
HIP_LAUNCH_PARAM_BUFFER_SIZE = ctypes.c_void_p(0x02)
HIP_LAUNCH_PARAM_END = ctypes.c_void_p(0x03)

_HIP_LIB: ctypes.CDLL | None = None
_MODULE_CACHE: Dict[Tuple[int, str], ctypes.c_void_p] = {}
_FUNC_CACHE: Dict[Tuple[int, str, str], ctypes.c_void_p] = {}


def _get_hip_lib() -> ctypes.CDLL:
    """Lazy-load libamdhip64.so and configure HIP driver API signatures."""
    global _HIP_LIB
    if _HIP_LIB is not None:
        return _HIP_LIB

    try:
        lib = ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        raise RuntimeError(
            "Failed to load libamdhip64.so; ROCm HIP runtime is required to launch GPU kernels."
        ) from exc

    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p

    lib.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    lib.hipModuleLoad.restype = ctypes.c_int

    lib.hipModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.hipModuleGetFunction.restype = ctypes.c_int

    lib.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,  # hipFunction_t f
        ctypes.c_uint,    # gridDimX
        ctypes.c_uint,    # gridDimY
        ctypes.c_uint,    # gridDimZ
        ctypes.c_uint,    # blockDimX
        ctypes.c_uint,    # blockDimY
        ctypes.c_uint,    # blockDimZ
        ctypes.c_uint,    # sharedMemBytes
        ctypes.c_void_p,  # hipStream_t stream
        ctypes.c_void_p,  # void** kernelParams
        ctypes.c_void_p,  # void** extra
    ]
    lib.hipModuleLaunchKernel.restype = ctypes.c_int

    _HIP_LIB = lib
    return lib


def _check_hip(lib: ctypes.CDLL, err: int, context: str) -> None:
    if err != 0:
        msg = lib.hipGetErrorString(err)
        err_str = msg.decode("utf-8", errors="replace") if msg else f"error code {err}"
        raise RuntimeError(f"HIP error in {context}: {err_str} ({err})")


def get_kernel_function(
    co_path: str, kernel_name: str, device_idx: int = 0
) -> ctypes.c_void_p:
    """Load a .co module (cached) and return the hipFunction_t handle for kernel_name."""
    func_key = (device_idx, co_path, kernel_name)
    cached_fn = _FUNC_CACHE.get(func_key)
    if cached_fn is not None:
        return cached_fn

    lib = _get_hip_lib()
    mod_key = (device_idx, co_path)
    mod = _MODULE_CACHE.get(mod_key)
    if mod is None:
        mod_ptr = ctypes.c_void_p()
        err = lib.hipModuleLoad(ctypes.byref(mod_ptr), co_path.encode("utf-8"))
        _check_hip(lib, err, f"hipModuleLoad({co_path})")
        mod = mod_ptr
        _MODULE_CACHE[mod_key] = mod

    fn_ptr = ctypes.c_void_p()
    err = lib.hipModuleGetFunction(
        ctypes.byref(fn_ptr), mod, kernel_name.encode("utf-8")
    )
    _check_hip(lib, err, f"hipModuleGetFunction({kernel_name})")
    _FUNC_CACHE[func_key] = fn_ptr
    return fn_ptr


def launch_kernel(
    fn: ctypes.c_void_p,
    grid: Tuple[int, int, int],
    block: Tuple[int, int, int],
    kernargs: bytes,
    shared_mem_bytes: int = 0,
    stream_ptr: int = 0,
) -> None:
    """Launch a loaded hipFunction_t with packed kernargs on the given HIP stream."""
    lib = _get_hip_lib()
    args_buf = ctypes.create_string_buffer(kernargs)
    args_size = ctypes.c_size_t(len(kernargs))
    extra = (ctypes.c_void_p * 5)(
        HIP_LAUNCH_PARAM_BUFFER_POINTER,
        ctypes.addressof(args_buf),
        HIP_LAUNCH_PARAM_BUFFER_SIZE,
        ctypes.addressof(args_size),
        HIP_LAUNCH_PARAM_END,
    )
    err = lib.hipModuleLaunchKernel(
        fn,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(shared_mem_bytes),
        ctypes.c_void_p(stream_ptr),
        None,
        ctypes.cast(extra, ctypes.c_void_p),
    )
    _check_hip(lib, err, "hipModuleLaunchKernel")
