"""Unit tests for pytorch_ext (pure-Python helpers, .co caching, and optional torch FakeTensor)."""

from __future__ import annotations

import os
import pytest

from generator.config import DataType
from pytorch_ext.ops import (
    choose_num_splits,
    get_or_compile_fa2_co,
    get_or_compile_fd_co,
    get_or_compile_fd_paged_co,
    pack_fa2_kernargs,
    pack_fd_paged_split_kernargs,
    pack_fd_reduce_kernargs,
    pack_fd_split_kernargs,
)


def test_choose_num_splits() -> None:
    assert choose_num_splits(1, 32, 8192) == 16
    assert choose_num_splits(8, 32, 8192) == 2
    assert choose_num_splits(1, 32, 64) == 1
    assert choose_num_splits(1, 32, 256) == 4


def test_kernarg_packing_sizes() -> None:
    fa2_args = pack_fa2_kernargs(1, 2, 3, 4, 512, 512, 32, 8, 0.125, True)
    assert len(fa2_args) == 72

    fd_split_args = pack_fd_split_kernargs(1, 2, 3, 4, 5, 6, 8192, 32, 8, 16, 0.125)
    assert len(fd_split_args) == 80

    fd_reduce_args = pack_fd_reduce_kernargs(1, 2, 3, 4, 32, 16, 128)
    assert len(fd_reduce_args) == 48

    fd_paged_args = pack_fd_paged_split_kernargs(1, 2, 3, 4, 5, 6, 7, 8, 64, 32, 8, 16, 0.125, 0.5)
    assert len(fd_paged_args) == 96


def test_co_cache_compile_and_reuse(tmp_path) -> None:
    cache_dir = str(tmp_path)

    fa2_co, fa2_name = get_or_compile_fa2_co(
        head_dim=128, dtype=DataType.FP16, cache_dir=cache_dir
    )
    assert os.path.isfile(fa2_co)
    assert fa2_name == "fa2_fwd_fp16_d128_r64_c64_v3_gfx942"
    fa2_mtime = os.path.getmtime(fa2_co)

    fa2_co_2, fa2_name_2 = get_or_compile_fa2_co(
        head_dim=128, dtype=DataType.FP16, cache_dir=cache_dir
    )
    assert fa2_co_2 == fa2_co
    assert fa2_name_2 == fa2_name
    assert os.path.getmtime(fa2_co_2) == fa2_mtime

    fd_co, split_name, reduce_name = get_or_compile_fd_co(
        head_dim=128, dtype=DataType.BF16, cache_dir=cache_dir
    )
    assert os.path.isfile(fd_co)
    assert split_name == "fd_split_kv"
    assert reduce_name == "fd_reduce"
    fd_mtime = os.path.getmtime(fd_co)

    fd_co_2, split_name_2, reduce_name_2 = get_or_compile_fd_co(
        head_dim=128, dtype=DataType.BF16, cache_dir=cache_dir
    )
    assert fd_co_2 == fd_co
    assert split_name_2 == split_name
    assert reduce_name_2 == reduce_name
    assert os.path.getmtime(fd_co_2) == fd_mtime

    fd_fp8_co, s_fp8, r_fp8 = get_or_compile_fd_co(
        head_dim=128, dtype=DataType.BF16, kv_dtype=DataType.FP8, cache_dir=cache_dir
    )
    assert os.path.isfile(fd_fp8_co)
    assert "kvfp8" in os.path.basename(fd_fp8_co)
    assert s_fp8 == "fd_split_kv" and r_fp8 == "fd_reduce"

    fd_paged_co, sp_p, rd_p = get_or_compile_fd_paged_co(
        head_dim=128, dtype=DataType.BF16, kv_dtype=DataType.FP8, cache_dir=cache_dir
    )
    assert os.path.isfile(fd_paged_co)
    assert "paged" in os.path.basename(fd_paged_co)
    assert sp_p == "fd_paged_split_kv" and rd_p == "fd_paged_reduce"


def test_torch_custom_op_registration_and_fake_tensor() -> None:
    torch = pytest.importorskip("torch")
    import pytorch_ext  # noqa: F401

    assert hasattr(torch.ops, "amdgpu_arch")
    assert hasattr(torch.ops.amdgpu_arch, "flash_attention")
    assert hasattr(torch.ops.amdgpu_arch, "flash_decoding")
    assert hasattr(torch.ops.amdgpu_arch, "flash_decoding_fp8_kv")

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q16 = torch.empty((2, 8, 128, 128), device="meta", dtype=torch.float16)
        k16 = torch.empty((2, 2, 128, 128), device="meta", dtype=torch.float16)
        v16 = torch.empty((2, 2, 128, 128), device="meta", dtype=torch.float16)
        out16 = torch.ops.amdgpu_arch.flash_attention(q16, k16, v16, True)
        assert out16.shape == (2, 8, 128, 128)
        assert out16.dtype == torch.float16

        if hasattr(torch, "float8_e4m3fnuz"):
            q8 = torch.empty((2, 8, 128, 128), device="meta", dtype=torch.float8_e4m3fnuz)
            k8 = torch.empty((2, 2, 128, 128), device="meta", dtype=torch.float8_e4m3fnuz)
            v8 = torch.empty((2, 2, 128, 128), device="meta", dtype=torch.float8_e4m3fnuz)
            out8 = torch.ops.amdgpu_arch.flash_attention(q8, k8, v8, False)
            assert out8.shape == (2, 8, 128, 128)
            assert out8.dtype == torch.float16

        qd = torch.empty((2, 8, 1, 128), device="meta", dtype=torch.bfloat16)
        kd = torch.empty((2, 2, 512, 128), device="meta", dtype=torch.bfloat16)
        vd = torch.empty((2, 2, 512, 128), device="meta", dtype=torch.bfloat16)
        outd = torch.ops.amdgpu_arch.flash_decoding(qd, kd, vd, 0)
        assert outd.shape == (2, 8, 1, 128)
        assert outd.dtype == torch.bfloat16

        if hasattr(torch, "float8_e4m3fnuz"):
            kd8 = torch.empty((2, 2, 512, 128), device="meta", dtype=torch.float8_e4m3fnuz)
            vd8 = torch.empty((2, 2, 512, 128), device="meta", dtype=torch.float8_e4m3fnuz)
            outd8 = torch.ops.amdgpu_arch.flash_decoding_fp8_kv(qd, kd8, vd8, 0.5, 0.5, 0)
            assert outd8.shape == (2, 8, 1, 128)
            assert outd8.dtype == torch.bfloat16
