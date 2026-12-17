from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
import struct
import subprocess
from typing import Tuple

from generator.config import DataType
from generator.isa import (
    DEFAULT_CLANG_PATH,
    FunctionArgument,
    FunctionArgumentList,
    FunctionMeta,
    GpuContext,
    MultiKernelMeta,
    Sgpr,
    SgprRange,
    Vgpr,
    VgprRange,
    gpu_function,
)


@dataclass
class FlashDecodingConfig:
    """Configuration for Two-Pass Split-KV FlashDecoding (S_q = 1) on gfx942."""

    head_dim: int = 128
    num_waves: int = 4
    dtype: DataType = DataType.FP16
    kv_dtype: DataType | None = None
    paged: bool = False
    block_size: int = 16
    gqa_group_size: int = 1
    arch: str = "gfx942"

    def __post_init__(self) -> None:
        if self.head_dim not in (64, 128, 256):
            raise ValueError(f"Unsupported head_dim={self.head_dim}, expected 64, 128, or 256")
        if self.num_waves not in (1, 2, 4):
            raise ValueError(f"num_waves must be 1, 2, or 4, got {self.num_waves}")
        if self.paged and self.block_size != 16:
            raise ValueError(f"Paged FlashDecoding requires block_size=16, got {self.block_size}")
        if self.gqa_group_size not in (1, 4):
            raise ValueError(
                f"gqa_group_size must be 1 or 4, got {self.gqa_group_size}"
            )
        if self.dtype not in (DataType.FP16, DataType.BF16):
            raise ValueError(f"Unsupported dtype={self.dtype}, expected FP16 or BF16")
        if self.kv_dtype is None:
            self.kv_dtype = self.dtype
        if self.kv_dtype not in (DataType.FP16, DataType.BF16, DataType.FP8):
            raise ValueError(
                f"Unsupported kv_dtype={self.kv_dtype}, expected FP16, BF16, or FP8"
            )
        if self.kv_dtype != DataType.FP8 and self.kv_dtype != self.dtype:
            raise ValueError(
                f"kv_dtype={self.kv_dtype} must match dtype={self.dtype} unless FP8"
            )

    @property
    def kv_elem_bytes(self) -> int:
        return 1 if self.kv_dtype == DataType.FP8 else 2

    @property
    def kv_packed_dwords(self) -> int:
        return self.elems_per_lane // (4 if self.kv_dtype == DataType.FP8 else 2)

    @property
    def num_workitems(self) -> int:
        return self.num_waves * 64

    @property
    def num_subgroups(self) -> int:
        # Each Wave64 is partitioned into 4x 16-lane sub-groups
        return self.num_waves * 4

    @property
    def elems_per_lane(self) -> int:
        return self.head_dim // 16

    @property
    def lds_o_bytes(self) -> int:
        return self.num_subgroups * self.head_dim * 4

    @property
    def lds_usage_bytes(self) -> int:
        # LDS_O [num_subgroups, head_dim] FP32 + LDS_m [num_subgroups] FP32 + LDS_l [num_subgroups] FP32
        return self.lds_o_bytes + self.num_subgroups * 2 * 4


def default_fd_split_arguments() -> FunctionArgumentList:
    """80-byte kernarg ABI for FlashDecoding Pass 1 (Split-KV)."""
    return [
        FunctionArgument("global_buffer", "q", None, 8),
        FunctionArgument("global_buffer", "k", None, 8),
        FunctionArgument("global_buffer", "v", None, 8),
        FunctionArgument("global_buffer", "partial_o", None, 8),
        FunctionArgument("global_buffer", "partial_m", None, 8),
        FunctionArgument("global_buffer", "partial_l", None, 8),
        FunctionArgument("by_value", "seq_kv", None, 4),
        FunctionArgument("by_value", "num_heads_q", None, 4),
        FunctionArgument("by_value", "num_heads_kv", None, 4),
        FunctionArgument("by_value", "num_splits", None, 4),
        FunctionArgument("by_value", "scale_log2e", None, 4),
        FunctionArgument("by_value", "v_scale", None, 4),
        FunctionArgument("by_value", "softcap_log2e", None, 4),
        FunctionArgument("by_value", "two_over_softcap", None, 4),
    ]


def default_fd_paged_split_arguments() -> FunctionArgumentList:
    """96-byte kernarg ABI for Paged FlashDecoding Pass 1 (Split-KV, block_size=16)."""
    return [
        FunctionArgument("global_buffer", "q", None, 8),
        FunctionArgument("global_buffer", "k_cache", None, 8),
        FunctionArgument("global_buffer", "v_cache", None, 8),
        FunctionArgument("global_buffer", "partial_o", None, 8),
        FunctionArgument("global_buffer", "partial_m", None, 8),
        FunctionArgument("global_buffer", "partial_l", None, 8),
        FunctionArgument("global_buffer", "block_table", None, 8),
        FunctionArgument("global_buffer", "seq_lens", None, 8),
        FunctionArgument("by_value", "max_num_blocks", None, 4),
        FunctionArgument("by_value", "num_heads_q", None, 4),
        FunctionArgument("by_value", "num_heads_kv", None, 4),
        FunctionArgument("by_value", "num_splits", None, 4),
        FunctionArgument("by_value", "scale_log2e", None, 4),
        FunctionArgument("by_value", "v_scale", None, 4),
        FunctionArgument("by_value", "softcap_log2e", None, 4),
        FunctionArgument("by_value", "two_over_softcap", None, 4),
    ]


def default_fd_reduce_arguments() -> FunctionArgumentList:
    """48-byte kernarg ABI for FlashDecoding Pass 2 (LSE Reduce)."""
    return [
        FunctionArgument("global_buffer", "partial_o", None, 8),
        FunctionArgument("global_buffer", "partial_m", None, 8),
        FunctionArgument("global_buffer", "partial_l", None, 8),
        FunctionArgument("global_buffer", "o", None, 8),
        FunctionArgument("by_value", "num_heads_q", None, 4),
        FunctionArgument("by_value", "num_splits", None, 4),
        FunctionArgument("by_value", "head_dim", None, 4),
        FunctionArgument("by_value", "pad", None, 4),
    ]


def _float_bits(val: float) -> int:
    return int.from_bytes(struct.pack("f", val), "little")


def _emit_unpack_16bit_to_f32(
    context: GpuContext,
    packed_base: int,
    num_packed_dwords: int,
    f32_regs: list[Vgpr],
    dtype: DataType,
    s_bf16_mask: Sgpr | None,
) -> None:
    """Unpack packed FP16 or BF16 dwords into FP32 VGPRs."""
    for d_idx in range(num_packed_dwords):
        src = Vgpr(packed_base + d_idx)
        dst_lo = f32_regs[d_idx * 2]
        dst_hi = f32_regs[d_idx * 2 + 1]
        if dtype == DataType.FP16:
            context.v_cvt_f32_f16(dst_lo, src)
            context.v_lshrrev_b32(dst_hi, 16, src)
            context.v_cvt_f32_f16(dst_hi, dst_hi)
        else:
            assert s_bf16_mask is not None
            context.v_lshlrev_b32(dst_lo, 16, src)
            context.v_and_b32(dst_hi, s_bf16_mask, src)


def _emit_unpack_fp8_to_f32(
    context: GpuContext,
    packed_base: int,
    num_packed_dwords: int,
    f32_regs: list[Vgpr],
) -> None:
    """Unpack packed FP8 E4M3FNUZ dwords (4 bytes/dword) into FP32 VGPRs."""
    for d_idx in range(num_packed_dwords):
        src = Vgpr(packed_base + d_idx)
        context.v_cvt_pk_f32_fp8(VgprRange(f32_regs[d_idx * 4].index, 2), src, word_sel=0)
        context.v_cvt_pk_f32_fp8(VgprRange(f32_regs[d_idx * 4 + 2].index, 2), src, word_sel=1)


@gpu_function
def flash_decoding_split_kv(
    context: GpuContext,
    name: str,
    arch: str,
    config: FlashDecodingConfig,
    arguments: FunctionArgumentList,
) -> str:
    """
    FlashDecoding Pass 1 (Split-KV):
    Grid: (num_splits, H_q, B), Block: (num_waves * 64, 1, 1).
    Each Wave64 is split into 4x 16-lane sub-groups; each sub-group owns one token at a time.
    """
    meta = FunctionMeta(name, arguments)
    meta.group_segment_fixed_size = config.lds_usage_bytes
    meta.workgroup_size = config.num_workitems

    @contextmanager
    def alloc_tmp_sgpr(num_regs: int):
        sgpr = (
            SgprRange(context.sgpr_counter, num_regs)
            if num_regs > 1
            else Sgpr(context.sgpr_counter)
        )
        context.sgpr_counter += num_regs
        context.max_sgpr = max(context.max_sgpr, context.sgpr_counter)
        try:
            yield sgpr
        finally:
            context.sgpr_counter -= num_regs

    @contextmanager
    def alloc_tmp_vgpr(num_regs: int):
        vgpr = (
            VgprRange(context.vgpr_counter, num_regs)
            if num_regs > 1
            else Vgpr(context.vgpr_counter)
        )
        context.vgpr_counter += num_regs
        context.max_vgpr = max(context.max_vgpr, context.vgpr_counter)
        try:
            yield vgpr
        finally:
            context.vgpr_counter -= num_regs

    def implementation(cfg: FlashDecodingConfig) -> str:
        lbl = lambda s: f".L_{name}_{s}"
        elems_per_lane = cfg.elems_per_lane  # 8 for D=128, 4 for D=64
        kv_packed_dwords = cfg.kv_packed_dwords  # FP16/BF16: 4/2; FP8: 2/1
        g = cfg.gqa_group_size

        # Reserve system SGPRs: s[0:1]=kernarg, s[2]=split_id, s[3]=h_q, s[4]=b
        s_k_base = 5
        s_k_end = 6
        s_h_kv = 7
        s_kernargs = 8  # 4-aligned; 80 bytes = 20 dwords (contiguous), 96 bytes = 24 dwords (paged)
        num_kern_dwords = 24 if cfg.paged else 20
        context.sgpr_counter = s_kernargs + num_kern_dwords

        if cfg.paged:
            s_bt_ptr = s_kernargs + 12
            s_sl_ptr = s_kernargs + 14
            s_max_blks = s_kernargs + 16
            s_num_hq = s_kernargs + 17
            s_num_hkv = s_kernargs + 18
            s_num_splits = s_kernargs + 19
            s_scale_log2e = s_kernargs + 20
            s_v_scale = s_kernargs + 21
            s_softcap_log2e = s_kernargs + 22
            s_two_over_cap = s_kernargs + 23
            s_seq_kv = context.sgpr_counter; context.sgpr_counter += 1
            if context.sgpr_counter % 2 != 0:
                context.sgpr_counter += 1
            s_bt_row_lo = context.sgpr_counter; context.sgpr_counter += 1
            s_bt_row_hi = context.sgpr_counter; context.sgpr_counter += 1
        else:
            s_seq_kv = s_kernargs + 12
            s_num_hq = s_kernargs + 13
            s_num_hkv = s_kernargs + 14
            s_num_splits = s_kernargs + 15
            s_scale_log2e = s_kernargs + 16
            s_v_scale = s_kernargs + 17
            s_softcap_log2e = s_kernargs + 18
            s_two_over_cap = s_kernargs + 19

        # 4-aligned SRDs for Q, K, V, partial_o, partial_m, partial_l
        s_srd_q = ((context.sgpr_counter + 3) // 4) * 4
        context.sgpr_counter = s_srd_q + 4
        s_srd_k = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_v = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_po = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_pm = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_pl = context.sgpr_counter; context.sgpr_counter += 4

        s_head_dim = context.sgpr_counter; context.sgpr_counter += 1
        s_bf16_mask = context.sgpr_counter; context.sgpr_counter += 1
        s_neg_inf = context.sgpr_counter; context.sgpr_counter += 1
        if context.sgpr_counter % 2 != 0:
            context.sgpr_counter += 1
        context.max_sgpr = max(context.max_sgpr, context.sgpr_counter)

        # VGPR allocations (v[0] = t_id)
        context.vgpr_counter = 1
        v_tid = 0
        v_sg_id = context.vgpr_counter; context.vgpr_counter += 1
        v_sg_lane = context.vgpr_counter; context.vgpr_counter += 1
        v_perm1 = context.vgpr_counter; context.vgpr_counter += 1
        v_perm2 = context.vgpr_counter; context.vgpr_counter += 1
        v_perm4 = context.vgpr_counter; context.vgpr_counter += 1
        v_perm8 = context.vgpr_counter; context.vgpr_counter += 1
        v_m = [context.vgpr_counter + i for i in range(g)]
        context.vgpr_counter += g
        v_l = [context.vgpr_counter + i for i in range(g)]
        context.vgpr_counter += g
        v_oob = context.vgpr_counter; context.vgpr_counter += 1
        v_neg_inf = context.vgpr_counter; context.vgpr_counter += 1

        # Q unpacked FP32 (g * elems_per_lane) + O accumulator FP32 (g * elems_per_lane, even-aligned for ds_write_b128)
        v_q_f32: list[list[int]] = []
        for _ in range(g):
            v_q_f32.append([context.vgpr_counter + i for i in range(elems_per_lane)])
            context.vgpr_counter += elems_per_lane
        v_o_f32: list[list[int]] = []
        for _ in range(g):
            if context.vgpr_counter % 2 != 0:
                context.vgpr_counter += 1
            v_o_f32.append([context.vgpr_counter + i for i in range(elems_per_lane)])
            context.vgpr_counter += elems_per_lane

        # Packed K and V load buffers (double-buffered, even-aligned when >1 dword)
        if kv_packed_dwords > 1 and context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        v_k_pack = context.vgpr_counter; context.vgpr_counter += kv_packed_dwords
        if kv_packed_dwords > 1 and context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        v_v_pack = context.vgpr_counter; context.vgpr_counter += kv_packed_dwords
        if kv_packed_dwords > 1 and context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        v_k_pack_b = context.vgpr_counter; context.vgpr_counter += kv_packed_dwords
        if kv_packed_dwords > 1 and context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        v_v_pack_b = context.vgpr_counter; context.vgpr_counter += kv_packed_dwords

        # 1. Load kernargs
        context.comment(f"Load FlashDecoding Split-KV kernargs ({num_kern_dwords * 4} bytes)")
        context.s_mov_b32(Sgpr(s_head_dim), cfg.head_dim)
        context.s_mov_b32(Sgpr(s_bf16_mask), 0xFFFF0000)
        context.s_mov_b32(Sgpr(s_neg_inf), _float_bits(-1e30))
        context.s_load_dwordx4(SgprRange(s_kernargs, 4), SgprRange(0, 2), 0)
        context.s_load_dwordx4(SgprRange(s_kernargs + 4, 4), SgprRange(0, 2), 16)
        context.s_load_dwordx4(SgprRange(s_kernargs + 8, 4), SgprRange(0, 2), 32)
        context.s_load_dwordx4(SgprRange(s_kernargs + 12, 4), SgprRange(0, 2), 48)
        if cfg.paged:
            context.s_load_dwordx4(SgprRange(s_kernargs + 16, 4), SgprRange(0, 2), 64)
            context.s_load_dwordx4(SgprRange(s_kernargs + 20, 4), SgprRange(0, 2), 80)
        else:
            context.s_load_dwordx4(SgprRange(s_kernargs + 16, 4), SgprRange(0, 2), 64)
        context.s_waitcnt(lgkmcnt=0)

        # 2. Setup SRDs and split bounds
        context.comment("Setup SRDs (Q, K, V, partial_O/m/l) and split range")
        with alloc_tmp_sgpr(5) as stmp:
            s_t0, s_t1, s_lo, s_hi, s_hq_base = stmp.split(1)
            if g == 1:
                context.s_mov_b32(s_hq_base, Sgpr(3))
            else:
                # grid_y = num_heads_q // 4 -> s_hq_base = wg_id_y * 4
                context.s_lshl_b32(s_hq_base, Sgpr(3), 2)
            # h_kv = s_hq_base // (H_q // H_kv)
            context.s_div_u32(s_t0, s_t1, Sgpr(s_num_hq), Sgpr(s_num_hkv), label_prefix=lbl("gqa_ratio_"))
            context.s_div_u32(Sgpr(s_h_kv), s_t1, s_hq_base, s_t0, label_prefix=lbl("gqa_hkv_"))

            # Q head idx = b * H_q + s_hq_base; Q size = g * head_dim * 2 bytes
            context.s_mul_i32(s_t0, Sgpr(4), Sgpr(s_num_hq))
            context.s_add_i32(s_t0, s_t0, s_hq_base)
            context.s_mov_b32(s_t1, cfg.head_dim * 2)
            context.s_mul_i32(s_lo, s_t0, s_t1)
            context.s_mul_hi_u32(s_hi, s_t0, s_t1)
            context.s_add_u32(Sgpr(s_srd_q), Sgpr(s_kernargs), s_lo)
            context.s_addc_u32(Sgpr(s_srd_q + 1), Sgpr(s_kernargs + 1), s_hi)
            context.s_mov_b32(Sgpr(s_srd_q + 2), g * cfg.head_dim * 2)
            context.s_mov_b32(Sgpr(s_srd_q + 3), 0x20000)

            # partial_O head idx = b * H_q + s_hq_base; stride = num_splits * head_dim * 4 bytes
            context.s_mul_i32(s_t1, Sgpr(s_num_splits), cfg.head_dim * 4)
            context.s_mul_i32(s_lo, s_t0, s_t1)
            context.s_mul_hi_u32(s_hi, s_t0, s_t1)
            context.s_add_u32(Sgpr(s_srd_po), Sgpr(s_kernargs + 6), s_lo)
            context.s_addc_u32(Sgpr(s_srd_po + 1), Sgpr(s_kernargs + 7), s_hi)
            if g == 1:
                context.s_mov_b32(Sgpr(s_srd_po + 2), s_t1)
            else:
                context.s_lshl_b32(Sgpr(s_srd_po + 2), s_t1, 2)
            context.s_mov_b32(Sgpr(s_srd_po + 3), 0x20000)

            # partial_m, partial_l: stride = num_splits * 4 bytes
            context.s_mul_i32(s_t1, Sgpr(s_num_splits), 4)
            context.s_mul_i32(s_lo, s_t0, s_t1)
            context.s_mul_hi_u32(s_hi, s_t0, s_t1)
            for srd_dst, ptr_src in ((s_srd_pm, s_kernargs + 8), (s_srd_pl, s_kernargs + 10)):
                context.s_add_u32(Sgpr(srd_dst), Sgpr(ptr_src), s_lo)
                context.s_addc_u32(Sgpr(srd_dst + 1), Sgpr(ptr_src + 1), s_hi)
                if g == 1:
                    context.s_mov_b32(Sgpr(srd_dst + 2), s_t1)
                else:
                    context.s_lshl_b32(Sgpr(srd_dst + 2), s_t1, 2)
                context.s_mov_b32(Sgpr(srd_dst + 3), 0x20000)

            if cfg.paged:
                # s_seq_kv = seq_lens[b]
                context.s_mul_i32(s_lo, Sgpr(4), 4)
                context.s_add_u32(s_lo, Sgpr(s_sl_ptr), s_lo)
                context.s_addc_u32(s_hi, Sgpr(s_sl_ptr + 1), 0)
                context.s_load_dword(Sgpr(s_seq_kv), SgprRange(s_lo.index, 2), 0)
                # s_bt_row = block_table + b * max_num_blocks * 4
                context.s_mul_i32(s_t0, Sgpr(4), Sgpr(s_max_blks))
                context.s_lshl_b32(s_t1, s_t0, 2)
                context.s_mul_hi_u32(s_hi, s_t0, 4)
                context.s_add_u32(Sgpr(s_bt_row_lo), Sgpr(s_bt_ptr), s_t1)
                context.s_addc_u32(Sgpr(s_bt_row_hi), Sgpr(s_bt_ptr + 1), s_hi)
                context.s_waitcnt(lgkmcnt=0)

                block_head_bytes = cfg.block_size * cfg.head_dim * cfg.kv_elem_bytes
                context.s_mov_b32(Sgpr(s_srd_k + 2), block_head_bytes)
                context.s_mov_b32(Sgpr(s_srd_k + 3), 0x20000)
                context.s_mov_b32(Sgpr(s_srd_v + 2), block_head_bytes)
                context.s_mov_b32(Sgpr(s_srd_v + 3), 0x20000)

                # total_blocks = (s_seq_kv + 15) >> 4
                context.s_add_i32(s_t0, Sgpr(s_seq_kv), 15)
                context.s_lshr_b32(s_t0, s_t0, 4)
                # blocks_per_split = (total_blocks + num_splits - 1) // num_splits
                context.s_add_i32(s_t0, s_t0, Sgpr(s_num_splits))
                context.s_sub_i32(s_t0, s_t0, 1)
                context.s_div_u32(s_lo, s_t1, s_t0, Sgpr(s_num_splits), label_prefix=lbl("bps_"))
                # s_k_base = split_id * blocks_per_split * 16
                context.s_mul_i32(Sgpr(s_k_base), Sgpr(2), s_lo)
                context.s_lshl_b32(Sgpr(s_k_base), Sgpr(s_k_base), 4)
                # s_k_end = min(s_k_base + blocks_per_split * 16, s_seq_kv)
                context.s_lshl_b32(s_t0, s_lo, 4)
                context.s_add_i32(Sgpr(s_k_end), Sgpr(s_k_base), s_t0)
                context.s_cmp_lt_u32(Sgpr(s_k_end), Sgpr(s_seq_kv))
                context.s_cselect_b32(Sgpr(s_k_end), Sgpr(s_k_end), Sgpr(s_seq_kv))
            else:
                # K, V head idx = b * H_kv + h_kv; head_bytes = seq_kv * head_dim * kv_elem_bytes
                context.s_mul_i32(s_t0, Sgpr(4), Sgpr(s_num_hkv))
                context.s_add_i32(s_t0, s_t0, Sgpr(s_h_kv))
                context.s_mul_i32(s_t1, Sgpr(s_seq_kv), cfg.head_dim * cfg.kv_elem_bytes)
                context.s_mul_i32(s_lo, s_t0, s_t1)
                context.s_mul_hi_u32(s_hi, s_t0, s_t1)
                for srd_dst, ptr_src in ((s_srd_k, s_kernargs + 2), (s_srd_v, s_kernargs + 4)):
                    context.s_add_u32(Sgpr(srd_dst), Sgpr(ptr_src), s_lo)
                    context.s_addc_u32(Sgpr(srd_dst + 1), Sgpr(ptr_src + 1), s_hi)
                    context.s_mov_b32(Sgpr(srd_dst + 2), s_t1)
                    context.s_mov_b32(Sgpr(srd_dst + 3), 0x20000)

                # tokens_per_split = (seq_kv + num_splits - 1) // num_splits
                context.s_add_i32(s_t0, Sgpr(s_seq_kv), Sgpr(s_num_splits))
                context.s_sub_i32(s_t0, s_t0, 1)
                context.s_div_u32(s_lo, s_t1, s_t0, Sgpr(s_num_splits), label_prefix=lbl("tps_"))
                # s_k_base = split_id * tokens_per_split
                context.s_mul_i32(Sgpr(s_k_base), Sgpr(2), s_lo)
                # s_k_end = min(s_k_base + tokens_per_split, seq_kv)
                context.s_add_i32(Sgpr(s_k_end), Sgpr(s_k_base), s_lo)
                context.s_cmp_lt_u32(Sgpr(s_k_end), Sgpr(s_seq_kv))
                context.s_cselect_b32(Sgpr(s_k_end), Sgpr(s_k_end), Sgpr(s_seq_kv))

        # 3. Sub-group coordinates and ds_bpermute_b32 addresses
        context.v_lshrrev_b32(Vgpr(v_sg_id), 4, Vgpr(v_tid))
        context.v_and_b32(Vgpr(v_sg_lane), 15, Vgpr(v_tid))
        context.v_mov_b32(Vgpr(v_oob), 0x7FFFFFFF)
        context.v_mov_b32(Vgpr(v_neg_inf), Sgpr(s_neg_inf))

        with alloc_tmp_vgpr(1) as v_wlane:
            context.v_and_b32(v_wlane, 63, Vgpr(v_tid))
            for vp, xor_mask in ((v_perm1, 1), (v_perm2, 2), (v_perm4, 4), (v_perm8, 8)):
                context.v_xor_b32(Vgpr(vp), v_wlane, xor_mask)
                context.v_lshlrev_b32(Vgpr(vp), 2, Vgpr(vp))

        # 4. Load Q once into v_q_f32[qi][0..elems_per_lane-1] and pre-scale by scale_log2e
        context.comment("Load Q into VGPRs and pre-multiply by scale_log2e")
        q_packed_dwords = elems_per_lane // 2
        with alloc_tmp_vgpr(q_packed_dwords + 3) as v_qtmp:
            v_qoff = Vgpr(v_qtmp.index)
            v_qoff_base = Vgpr(v_qtmp.index + 1)
            q_pack_base = v_qtmp.index + 2
            if q_pack_base % 2 != 0:
                q_pack_base += 1
            log2_epl = int(math.log2(elems_per_lane))
            context.v_lshlrev_b32(v_qoff_base, log2_epl + 1, Vgpr(v_sg_lane))
            for qi in range(g):
                if qi == 0:
                    context.v_mov_b32(v_qoff, v_qoff_base)
                else:
                    with alloc_tmp_sgpr(1) as s_q_head_off:
                        context.s_mov_b32(s_q_head_off, qi * cfg.head_dim * 2)
                        context.v_add_u32(v_qoff, v_qoff_base, s_q_head_off)
                if q_packed_dwords == 8:
                    context.buffer_load_dwordx4(
                        VgprRange(q_pack_base, 4), v_qoff, SgprRange(s_srd_q, 4), 0, 0
                    )
                    context.buffer_load_dwordx4(
                        VgprRange(q_pack_base + 4, 4), v_qoff, SgprRange(s_srd_q, 4), 0, 16
                    )
                elif q_packed_dwords == 4:
                    context.buffer_load_dwordx4(
                        VgprRange(q_pack_base, 4), v_qoff, SgprRange(s_srd_q, 4), 0, 0
                    )
                else:
                    context.buffer_load_dwordx2(
                        VgprRange(q_pack_base, 2), v_qoff, SgprRange(s_srd_q, 4), 0, 0
                    )
                context.s_waitcnt(vmcnt=0)
                q_regs = [Vgpr(idx) for idx in v_q_f32[qi]]
                _emit_unpack_16bit_to_f32(
                    context, q_pack_base, q_packed_dwords, q_regs, cfg.dtype, Sgpr(s_bf16_mask)
                )
                for qr in q_regs:
                    context.v_mul_f32(qr, qr, Sgpr(s_scale_log2e))

        # 5. Initialize online softmax state
        for qi in range(g):
            context.v_mov_b32(Vgpr(v_m[qi]), _float_bits(-1e20))
            context.v_mov_b32(Vgpr(v_l[qi]), 0)
            for idx in v_o_f32[qi]:
                context.v_mov_b32(Vgpr(idx), 0)

        # 6. Double-Buffered Software-Pipelined Split-KV Loop
        context.s_cmp_lt_u32(Sgpr(s_k_base), Sgpr(s_k_end))
        context.s_cbranch_scc0(lbl("kv_loop_end"))

        # Temp VGPRs: v_k_idx, v_goff, v_dot, v_tmp_p, v_m_new, v_alpha[g], v_p[g], (+1 align), v_kv_f32[elems_per_lane]
        loop_tmp_count = 5 + 2 * g + 1 + elems_per_lane
        log2_epl = int(math.log2(elems_per_lane))
        with alloc_tmp_vgpr(loop_tmp_count) as vtmp, alloc_tmp_sgpr(2) as stmp_knext:
            s_k_next = stmp_knext.split(1)[0]
            v_pool = vtmp.split(1)
            v_k_idx = v_pool[0]
            v_goff = v_pool[1]
            v_dot = v_pool[2]
            v_tmp_p = v_pool[3]
            v_m_new = v_pool[4]
            v_alpha_list = v_pool[5 : 5 + g]
            v_p_list = v_pool[5 + g : 5 + 2 * g]
            kv_base = 5 + 2 * g
            if (vtmp.index + kv_base) % 2 != 0:
                kv_base += 1
            v_kv_f32 = v_pool[kv_base : kv_base + elems_per_lane]

            def emit_issue_kv_load(s_k_pos: int, k_dst: int, v_dst: int) -> None:
                context.v_add_u32(v_k_idx, Vgpr(v_sg_id), Sgpr(s_k_pos))
                if cfg.paged:
                    with alloc_tmp_sgpr(4) as stmp:
                        s_t0, s_t1, s_lo, s_hi = stmp.split(1)
                        context.s_lshr_b32(s_t0, Sgpr(s_k_pos), 4)
                        context.s_lshl_b32(s_t0, s_t0, 2)
                        context.s_add_u32(s_lo, Sgpr(s_bt_row_lo), s_t0)
                        context.s_addc_u32(s_hi, Sgpr(s_bt_row_hi), 0)
                        context.s_load_dword(s_t0, SgprRange(s_lo.index, 2), 0)
                        context.s_waitcnt(lgkmcnt=0)
                        context.s_mul_i32(s_t1, s_t0, Sgpr(s_num_hkv))
                        context.s_add_i32(s_t1, s_t1, Sgpr(s_h_kv))
                        block_head_bytes = cfg.block_size * cfg.head_dim * cfg.kv_elem_bytes
                        context.s_mul_i32(s_lo, s_t1, block_head_bytes)
                        context.s_mul_hi_u32(s_hi, s_t1, block_head_bytes)
                        context.s_add_u32(Sgpr(s_srd_k), Sgpr(s_kernargs + 2), s_lo)
                        context.s_addc_u32(Sgpr(s_srd_k + 1), Sgpr(s_kernargs + 3), s_hi)
                        context.s_add_u32(Sgpr(s_srd_v), Sgpr(s_kernargs + 4), s_lo)
                        context.s_addc_u32(Sgpr(s_srd_v + 1), Sgpr(s_kernargs + 5), s_hi)
                    context.v_and_b32(v_goff, 15, v_k_idx)
                    context.v_mul_lo_u32(v_goff, v_goff, Sgpr(s_head_dim))
                else:
                    context.v_mul_lo_u32(v_goff, v_k_idx, Sgpr(s_head_dim))
                context.v_lshlrev_b32(v_tmp_p, log2_epl, Vgpr(v_sg_lane))
                context.v_add_u32(v_goff, v_goff, v_tmp_p)
                if cfg.kv_elem_bytes == 2:
                    context.v_lshlrev_b32(v_goff, 1, v_goff)
                context.v_cmp_gt_u32(Sgpr(s_k_end), v_k_idx)
                context.v_cndmask_b32(v_goff, Vgpr(v_oob), v_goff)

                if kv_packed_dwords == 8:
                    context.buffer_load_dwordx4(
                        VgprRange(k_dst, 4), v_goff, SgprRange(s_srd_k, 4), 0, 0
                    )
                    context.buffer_load_dwordx4(
                        VgprRange(k_dst + 4, 4), v_goff, SgprRange(s_srd_k, 4), 0, 16
                    )
                    context.buffer_load_dwordx4(
                        VgprRange(v_dst, 4), v_goff, SgprRange(s_srd_v, 4), 0, 0
                    )
                    context.buffer_load_dwordx4(
                        VgprRange(v_dst + 4, 4), v_goff, SgprRange(s_srd_v, 4), 0, 16
                    )
                elif kv_packed_dwords == 4:
                    context.buffer_load_dwordx4(
                        VgprRange(k_dst, 4), v_goff, SgprRange(s_srd_k, 4), 0, 0
                    )
                    context.buffer_load_dwordx4(
                        VgprRange(v_dst, 4), v_goff, SgprRange(s_srd_v, 4), 0, 0
                    )
                elif kv_packed_dwords == 2:
                    context.buffer_load_dwordx2(
                        VgprRange(k_dst, 2), v_goff, SgprRange(s_srd_k, 4), 0, 0
                    )
                    context.buffer_load_dwordx2(
                        VgprRange(v_dst, 2), v_goff, SgprRange(s_srd_v, 4), 0, 0
                    )
                else:
                    context.buffer_load_dword(
                        Vgpr(k_dst), v_goff, SgprRange(s_srd_k, 4), 0, 0
                    )
                    context.buffer_load_dword(
                        Vgpr(v_dst), v_goff, SgprRange(s_srd_v, 4), 0, 0
                    )

            softcap_id = [0]

            def emit_compute_kv_step(
                k_src: int, v_src: int, s_k_pos: int, vmcnt_k: int, vmcnt_v: int
            ) -> None:
                step_uid = softcap_id[0]
                softcap_id[0] += 1
                context.s_waitcnt(vmcnt=vmcnt_k)
                context.v_add_u32(v_k_idx, Vgpr(v_sg_id), Sgpr(s_k_pos))
                if cfg.kv_dtype == DataType.FP8:
                    _emit_unpack_fp8_to_f32(context, k_src, kv_packed_dwords, v_kv_f32)
                else:
                    _emit_unpack_16bit_to_f32(
                        context, k_src, kv_packed_dwords, v_kv_f32, cfg.dtype, Sgpr(s_bf16_mask)
                    )

                for qi in range(g):
                    q_regs_qi = [Vgpr(idx) for idx in v_q_f32[qi]]
                    context.v_mul_f32(v_dot, q_regs_qi[0], v_kv_f32[0])
                    for i in range(1, elems_per_lane):
                        context.v_fma_f32(v_dot, q_regs_qi[i], v_kv_f32[i], v_dot)

                    # 16-lane sub-group reduction
                    for vp in (v_perm1, v_perm2, v_perm4, v_perm8):
                        context.ds_bpermute_b32(v_tmp_p, Vgpr(vp), v_dot)
                        context.s_waitcnt(lgkmcnt=0)
                        context.v_add_f32(v_dot, v_dot, v_tmp_p)

                    # Optional logit softcap: softcap_log2e * tanh(dot / softcap_log2e)
                    context.s_cmp_eq_u32(Sgpr(s_softcap_log2e), 0)
                    context.s_cbranch_scc1(lbl(f"skip_softcap_{step_uid}_q{qi}"))
                    context.v_mul_f32(v_dot, Sgpr(s_two_over_cap), v_dot)
                    context.v_exp_f32(v_dot, v_dot)
                    context.s_nop(0)
                    context.v_add_f32(v_dot, 1.0, v_dot)
                    context.v_rcp_f32(v_dot, v_dot)
                    context.s_nop(0)
                    context.v_fma_f32(v_dot, -2.0, v_dot, 1.0)
                    context.v_mul_f32(v_dot, Sgpr(s_softcap_log2e), v_dot)
                    context.label(lbl(f"skip_softcap_{step_uid}_q{qi}"))

                    # Mask OOB sub-groups to -1e30 (keep v_k_idx intact across all qi)
                    context.v_cmp_gt_u32(Sgpr(s_k_end), v_k_idx)
                    context.v_cndmask_b32(v_dot, Vgpr(v_neg_inf), v_dot)

                    # Online softmax update for Q head qi
                    v_alpha = v_alpha_list[qi]
                    v_p = v_p_list[qi]
                    context.v_max_f32(v_m_new, Vgpr(v_m[qi]), v_dot)
                    context.v_sub_f32(v_alpha, Vgpr(v_m[qi]), v_m_new)
                    context.v_exp_f32(v_alpha, v_alpha)
                    context.v_sub_f32(v_p, v_dot, v_m_new)
                    context.v_exp_f32(v_p, v_p)
                    context.s_nop(0)

                    context.v_mul_f32(Vgpr(v_l[qi]), Vgpr(v_l[qi]), v_alpha)
                    context.v_add_f32(Vgpr(v_l[qi]), Vgpr(v_l[qi]), v_p)
                    context.v_mov_b32(Vgpr(v_m[qi]), v_m_new)

                context.s_waitcnt(vmcnt=vmcnt_v)
                if cfg.kv_dtype == DataType.FP8:
                    _emit_unpack_fp8_to_f32(context, v_src, kv_packed_dwords, v_kv_f32)
                else:
                    _emit_unpack_16bit_to_f32(
                        context, v_src, kv_packed_dwords, v_kv_f32, cfg.dtype, Sgpr(s_bf16_mask)
                    )
                for qi in range(g):
                    v_alpha = v_alpha_list[qi]
                    v_p = v_p_list[qi]
                    for i in range(elems_per_lane):
                        vo = Vgpr(v_o_f32[qi][i])
                        context.v_mul_f32(vo, vo, v_alpha)
                        context.v_fma_f32(vo, v_p, v_kv_f32[i], vo)

            kv_loads_per_buf = 2 if kv_packed_dwords == 8 else 1
            vm_k_loop = 3 * kv_loads_per_buf
            vm_v_loop = 2 * kv_loads_per_buf
            vm_k_tail = kv_loads_per_buf

            # Prologue: issue first KV load into buf0
            emit_issue_kv_load(s_k_base, v_k_pack, v_v_pack)

            context.label(lbl("kv_loop"))
            # Half 0: compute buf0 while prefetching buf1 (if next step exists)
            context.s_add_i32(s_k_next, Sgpr(s_k_base), cfg.num_subgroups)
            context.s_cmp_lt_u32(s_k_next, Sgpr(s_k_end))
            context.s_cbranch_scc0(lbl("kv_tail_buf0"))
            emit_issue_kv_load(s_k_next.index, v_k_pack_b, v_v_pack_b)
            emit_compute_kv_step(v_k_pack, v_v_pack, s_k_base, vmcnt_k=vm_k_loop, vmcnt_v=vm_v_loop)
            context.s_mov_b32(Sgpr(s_k_base), s_k_next)

            # Half 1: compute buf1 while prefetching buf0 (if next step exists)
            context.s_add_i32(s_k_next, Sgpr(s_k_base), cfg.num_subgroups)
            context.s_cmp_lt_u32(s_k_next, Sgpr(s_k_end))
            context.s_cbranch_scc0(lbl("kv_tail_buf1"))
            emit_issue_kv_load(s_k_next.index, v_k_pack, v_v_pack)
            emit_compute_kv_step(v_k_pack_b, v_v_pack_b, s_k_base, vmcnt_k=vm_k_loop, vmcnt_v=vm_v_loop)
            context.s_mov_b32(Sgpr(s_k_base), s_k_next)
            context.s_branch(lbl("kv_loop"))

            context.label(lbl("kv_tail_buf0"))
            emit_compute_kv_step(v_k_pack, v_v_pack, s_k_base, vmcnt_k=vm_k_tail, vmcnt_v=0)
            context.s_branch(lbl("kv_loop_end"))

            context.label(lbl("kv_tail_buf1"))
            emit_compute_kv_step(v_k_pack_b, v_v_pack_b, s_k_base, vmcnt_k=vm_k_tail, vmcnt_v=0)

        context.label(lbl("kv_loop_end"))

        if cfg.kv_dtype == DataType.FP8:
            for qi in range(g):
                for idx in v_o_f32[qi]:
                    context.v_mul_f32(Vgpr(idx), Vgpr(idx), Sgpr(s_v_scale))

        # 7. Cross-subgroup reduction via LDS
        context.comment("Cross-subgroup reduction via LDS -> store partial_O/m/l")
        with alloc_tmp_vgpr(elems_per_lane + 5) as vtmp:
            v_pool = vtmp.split(1)
            v_lds_o_off = v_pool[0]
            v_lds_ml_off = v_pool[1]
            v_m_sg = v_pool[2]
            v_l_sg = v_pool[3]
            v_w_sg = v_pool[4]
            v_o_sg_regs = v_pool[5 : 5 + elems_per_lane]
            log2_epl = int(math.log2(elems_per_lane))

            for qi in range(g):
                if qi > 0:
                    context.s_barrier()

                # lds_o_off = (v_sg_id * head_dim + v_sg_lane * elems_per_lane) * 4
                context.v_mul_lo_u32(v_lds_o_off, Vgpr(v_sg_id), Sgpr(s_head_dim))
                context.v_lshlrev_b32(v_m_sg, log2_epl, Vgpr(v_sg_lane))
                context.v_add_u32(v_lds_o_off, v_lds_o_off, v_m_sg)
                context.v_lshlrev_b32(v_lds_o_off, 2, v_lds_o_off)

                # lds_ml_off = v_sg_id * 4
                context.v_lshlrev_b32(v_lds_ml_off, 2, Vgpr(v_sg_id))

                # Store each subgroup's O, m, l to LDS
                for chunk in range(elems_per_lane // 4):
                    context.ds_write_b128(
                        v_lds_o_off, VgprRange(v_o_f32[qi][chunk * 4], 4), chunk * 16
                    )
                context.ds_write_b32(v_lds_ml_off, Vgpr(v_m[qi]), cfg.lds_o_bytes)
                context.ds_write_b32(
                    v_lds_ml_off, Vgpr(v_l[qi]), cfg.lds_o_bytes + cfg.num_subgroups * 4
                )
                context.s_waitcnt(lgkmcnt=0)
                context.s_barrier()

                # Read all subgroups in subgroup 0 (and others identically) to reduce
                context.v_mov_b32(v_lds_ml_off, 0)
                context.v_mov_b32(Vgpr(v_m[qi]), _float_bits(-1e20))
                for sg in range(cfg.num_subgroups):
                    context.ds_read_b32(v_m_sg, v_lds_ml_off, cfg.lds_o_bytes + sg * 4)
                    context.s_waitcnt(lgkmcnt=0)
                    context.v_max_f32(Vgpr(v_m[qi]), Vgpr(v_m[qi]), v_m_sg)

                # Accumulate weighted l and O across all subgroups
                context.v_lshlrev_b32(v_lds_o_off, log2_epl + 2, Vgpr(v_sg_lane))
                context.v_mov_b32(Vgpr(v_l[qi]), 0)
                for idx in v_o_f32[qi]:
                    context.v_mov_b32(Vgpr(idx), 0)

                for sg in range(cfg.num_subgroups):
                    context.ds_read_b32(v_m_sg, v_lds_ml_off, cfg.lds_o_bytes + sg * 4)
                    context.ds_read_b32(
                        v_l_sg, v_lds_ml_off, cfg.lds_o_bytes + cfg.num_subgroups * 4 + sg * 4
                    )
                    sg_o_off = sg * cfg.head_dim * 4
                    for i in range(elems_per_lane):
                        context.ds_read_b32(v_o_sg_regs[i], v_lds_o_off, sg_o_off + i * 4)
                    context.s_waitcnt(lgkmcnt=0)

                    context.v_sub_f32(v_w_sg, v_m_sg, Vgpr(v_m[qi]))
                    context.v_exp_f32(v_w_sg, v_w_sg)
                    context.s_nop(0)
                    context.v_fma_f32(Vgpr(v_l[qi]), v_l_sg, v_w_sg, Vgpr(v_l[qi]))
                    for i in range(elems_per_lane):
                        context.v_fma_f32(
                            Vgpr(v_o_f32[qi][i]), v_o_sg_regs[i], v_w_sg, Vgpr(v_o_f32[qi][i])
                        )

                # Store partial_O[(qi * num_splits + split_id), :] from lanes 0..15
                with alloc_tmp_sgpr(2) as stmp_po:
                    s_po_base, s_split_idx = stmp_po.split(1)
                    if qi == 0:
                        context.s_mov_b32(s_split_idx, Sgpr(2))
                    else:
                        context.s_mul_i32(s_po_base, Sgpr(s_num_splits), qi)
                        context.s_add_i32(s_split_idx, s_po_base, Sgpr(2))
                    context.s_mul_i32(s_po_base, s_split_idx, cfg.head_dim * 4)
                    context.v_add_u32(v_lds_o_off, v_lds_o_off, s_po_base)
                    context.v_cmp_gt_u32(16, Vgpr(v_tid))
                    context.v_cndmask_b32(v_lds_o_off, Vgpr(v_oob), v_lds_o_off)
                    for chunk in range(elems_per_lane // 4):
                        context.buffer_store_dwordx4(
                            VgprRange(v_o_f32[qi][chunk * 4], 4),
                            v_lds_o_off,
                            SgprRange(s_srd_po, 4),
                            0,
                            chunk * 16,
                        )

                    # Store partial_m[(qi * num_splits + split_id)] and partial_l[...] from lane 0
                    context.s_lshl_b32(s_po_base, s_split_idx, 2)
                    context.v_mov_b32(v_lds_ml_off, s_po_base)
                    context.v_cmp_gt_u32(1, Vgpr(v_tid))
                    context.v_cndmask_b32(v_lds_ml_off, Vgpr(v_oob), v_lds_ml_off)
                    context.buffer_store_dword(Vgpr(v_m[qi]), v_lds_ml_off, SgprRange(s_srd_pm, 4), 0, 0)
                    context.buffer_store_dword(Vgpr(v_l[qi]), v_lds_ml_off, SgprRange(s_srd_pl, 4), 0, 0)

        context.s_waitcnt(vmcnt=0)
        context.s_endpgm()
        return context.materialize()

    def body() -> str:
        return f"""
.globl {name}
.p2align 8
.type {name},@function
{name}:
{implementation(config)}
.L{name}_end:
    .size {name}, .L{name}_end - {name}
"""

    body_str = body()
    meta.sgpr_count = max(context.sgpr_counter, context.max_sgpr)
    meta.vgpr_count = max(context.vgpr_counter, context.max_vgpr)
    meta.agpr_count = max(context.agpr_counter, context.max_agpr)

    context.content.write(f'\n.amdgcn_target "amdgcn-amd-amdhsa--{arch}"\n.text\n')
    context.content.write(body_str)
    context.content.write(meta.ro_data())
    context.content.write(str(meta))
    return context.content.getvalue(), body_str, meta


@gpu_function
def flash_decoding_reduce(
    context: GpuContext,
    name: str,
    arch: str,
    config: FlashDecodingConfig,
    arguments: FunctionArgumentList,
) -> str:
    """
    FlashDecoding Pass 2 (Log-Sum-Exp Split-KV Reduction):
    Grid: (1, H_q, B), Block: (64, 1, 1).
    Lanes 0 .. (D/2 - 1) each own 2 output elements (2*lane, 2*lane+1).
    """
    meta = FunctionMeta(name, arguments)
    meta.group_segment_fixed_size = 0
    meta.workgroup_size = 64

    def implementation(cfg: FlashDecodingConfig) -> str:
        lbl = lambda s: f".L_{name}_{s}"

        # s[0:1]=kernarg, s[2]=unused(0), s[3]=h_q, s[4]=b
        s_split = 5
        s_kernargs = 8  # 4-aligned, 48 bytes = 12 dwords (s[8..19])
        context.sgpr_counter = s_kernargs + 12

        s_num_hq = s_kernargs + 8
        s_num_splits = s_kernargs + 9
        s_head_dim = s_kernargs + 10

        s_srd_po = ((context.sgpr_counter + 3) // 4) * 4
        context.sgpr_counter = s_srd_po + 4
        s_srd_pm = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_pl = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_o = context.sgpr_counter; context.sgpr_counter += 4
        s_t0 = context.sgpr_counter; context.sgpr_counter += 1
        s_t1 = context.sgpr_counter; context.sgpr_counter += 1
        s_lo = context.sgpr_counter; context.sgpr_counter += 1
        s_hi = context.sgpr_counter; context.sgpr_counter += 1
        s_po_stride = context.sgpr_counter; context.sgpr_counter += 1
        s_perm_bf16 = context.sgpr_counter; context.sgpr_counter += 1
        context.max_sgpr = max(context.max_sgpr, context.sgpr_counter)

        # VGPRs (v[0] = t_id)
        v_tid = 0
        v_m_glob = 1
        v_l_glob = 2
        v_oob = 3
        v_o0 = 4
        v_o1 = 5
        v_ms = 6
        v_ls = 7
        v_po0 = 8
        v_po1 = 9
        v_po2 = 10
        v_po3 = 11
        v_w = 12
        v_po_off = 13
        v_ml_off = 14
        v_inv_l = 15
        v_tmp0 = 16
        v_tmp1 = 17
        v_o2 = 18
        v_o3 = 19
        context.vgpr_counter = 20
        context.max_vgpr = 20

        context.comment("Load FlashDecoding Reduce kernargs (48 bytes)")
        context.s_load_dwordx4(SgprRange(s_kernargs, 4), SgprRange(0, 2), 0)
        context.s_load_dwordx4(SgprRange(s_kernargs + 4, 4), SgprRange(0, 2), 16)
        context.s_load_dwordx4(SgprRange(s_kernargs + 8, 4), SgprRange(0, 2), 32)
        context.s_waitcnt(lgkmcnt=0)

        # Head offset for b * H_q + h_q
        context.s_mul_i32(Sgpr(s_t0), Sgpr(4), Sgpr(s_num_hq))
        context.s_add_i32(Sgpr(s_t0), Sgpr(s_t0), Sgpr(3))

        # partial_O stride = num_splits * head_dim * 4
        context.s_mul_i32(Sgpr(s_po_stride), Sgpr(s_head_dim), 4)
        context.s_mul_i32(Sgpr(s_t1), Sgpr(s_num_splits), Sgpr(s_po_stride))
        context.s_mul_i32(Sgpr(s_lo), Sgpr(s_t0), Sgpr(s_t1))
        context.s_mul_hi_u32(Sgpr(s_hi), Sgpr(s_t0), Sgpr(s_t1))
        context.s_add_u32(Sgpr(s_srd_po), Sgpr(s_kernargs), Sgpr(s_lo))
        context.s_addc_u32(Sgpr(s_srd_po + 1), Sgpr(s_kernargs + 1), Sgpr(s_hi))
        context.s_mov_b32(Sgpr(s_srd_po + 2), Sgpr(s_t1))
        context.s_mov_b32(Sgpr(s_srd_po + 3), 0x20000)

        # partial_m, partial_l stride = num_splits * 4
        context.s_mul_i32(Sgpr(s_t1), Sgpr(s_num_splits), 4)
        context.s_mul_i32(Sgpr(s_lo), Sgpr(s_t0), Sgpr(s_t1))
        context.s_mul_hi_u32(Sgpr(s_hi), Sgpr(s_t0), Sgpr(s_t1))
        for srd_dst, ptr_src in ((s_srd_pm, s_kernargs + 2), (s_srd_pl, s_kernargs + 4)):
            context.s_add_u32(Sgpr(srd_dst), Sgpr(ptr_src), Sgpr(s_lo))
            context.s_addc_u32(Sgpr(srd_dst + 1), Sgpr(ptr_src + 1), Sgpr(s_hi))
            context.s_mov_b32(Sgpr(srd_dst + 2), Sgpr(s_t1))
            context.s_mov_b32(Sgpr(srd_dst + 3), 0x20000)

        # O head stride = head_dim * 2
        context.s_mul_i32(Sgpr(s_t1), Sgpr(s_head_dim), 2)
        context.s_mul_i32(Sgpr(s_lo), Sgpr(s_t0), Sgpr(s_t1))
        context.s_mul_hi_u32(Sgpr(s_hi), Sgpr(s_t0), Sgpr(s_t1))
        context.s_add_u32(Sgpr(s_srd_o), Sgpr(s_kernargs + 6), Sgpr(s_lo))
        context.s_addc_u32(Sgpr(s_srd_o + 1), Sgpr(s_kernargs + 7), Sgpr(s_hi))
        context.s_mov_b32(Sgpr(s_srd_o + 2), Sgpr(s_t1))
        context.s_mov_b32(Sgpr(s_srd_o + 3), 0x20000)

        context.v_mov_b32(Vgpr(v_oob), 0x7FFFFFFF)
        context.v_mov_b32(Vgpr(v_m_glob), _float_bits(-1e20))
        context.v_mov_b32(Vgpr(v_l_glob), 0)
        context.v_mov_b32(Vgpr(v_o0), 0)
        context.v_mov_b32(Vgpr(v_o1), 0)
        if cfg.head_dim == 256:
            context.v_mov_b32(Vgpr(v_o2), 0)
            context.v_mov_b32(Vgpr(v_o3), 0)

        # Pass 2a: find m_global = max_s partial_m[s]
        context.s_mov_b32(Sgpr(s_split), 0)
        context.label(lbl("max_loop"))
        context.s_cmp_lt_u32(Sgpr(s_split), Sgpr(s_num_splits))
        context.s_cbranch_scc0(lbl("max_loop_end"))
        context.s_lshl_b32(Sgpr(s_t0), Sgpr(s_split), 2)
        context.v_mov_b32(Vgpr(v_ml_off), Sgpr(s_t0))
        context.buffer_load_dword(Vgpr(v_ms), Vgpr(v_ml_off), SgprRange(s_srd_pm, 4), 0, 0)
        context.s_waitcnt(vmcnt=0)
        context.v_max_f32(Vgpr(v_m_glob), Vgpr(v_m_glob), Vgpr(v_ms))
        context.s_add_i32(Sgpr(s_split), Sgpr(s_split), 1)
        context.s_branch(lbl("max_loop"))
        context.label(lbl("max_loop_end"))

        # Pass 2b: accumulate weighted partial_l and partial_o
        context.s_mov_b32(Sgpr(s_split), 0)
        context.label(lbl("acc_loop"))
        context.s_cmp_lt_u32(Sgpr(s_split), Sgpr(s_num_splits))
        context.s_cbranch_scc0(lbl("acc_loop_end"))

        context.s_lshl_b32(Sgpr(s_t0), Sgpr(s_split), 2)
        context.v_mov_b32(Vgpr(v_ml_off), Sgpr(s_t0))
        context.buffer_load_dword(Vgpr(v_ms), Vgpr(v_ml_off), SgprRange(s_srd_pm, 4), 0, 0)
        context.buffer_load_dword(Vgpr(v_ls), Vgpr(v_ml_off), SgprRange(s_srd_pl, 4), 0, 0)

        # po_off = (v_tid * elems < head_dim) ? (split * po_stride + v_tid * elem_bytes) : 0x7FFFFFFF
        context.s_mul_i32(Sgpr(s_t0), Sgpr(s_split), Sgpr(s_po_stride))
        if cfg.head_dim == 256:
            context.v_lshlrev_b32(Vgpr(v_po_off), 4, Vgpr(v_tid))
            context.v_add_u32(Vgpr(v_po_off), Vgpr(v_po_off), Sgpr(s_t0))
            context.buffer_load_dwordx4(
                VgprRange(v_po0, 4), Vgpr(v_po_off), SgprRange(s_srd_po, 4), 0, 0
            )
        else:
            context.v_lshlrev_b32(Vgpr(v_po_off), 3, Vgpr(v_tid))
            context.v_add_u32(Vgpr(v_po_off), Vgpr(v_po_off), Sgpr(s_t0))
            context.s_lshr_b32(Sgpr(s_t1), Sgpr(s_head_dim), 1)
            context.v_cmp_gt_u32(Sgpr(s_t1), Vgpr(v_tid))
            context.v_cndmask_b32(Vgpr(v_po_off), Vgpr(v_oob), Vgpr(v_po_off))
            context.buffer_load_dwordx2(
                VgprRange(v_po0, 2), Vgpr(v_po_off), SgprRange(s_srd_po, 4), 0, 0
            )
        context.s_waitcnt(vmcnt=0)

        context.v_sub_f32(Vgpr(v_w), Vgpr(v_ms), Vgpr(v_m_glob))
        context.v_exp_f32(Vgpr(v_w), Vgpr(v_w))
        context.s_nop(0)
        context.v_fma_f32(Vgpr(v_l_glob), Vgpr(v_ls), Vgpr(v_w), Vgpr(v_l_glob))
        context.v_fma_f32(Vgpr(v_o0), Vgpr(v_po0), Vgpr(v_w), Vgpr(v_o0))
        context.v_fma_f32(Vgpr(v_o1), Vgpr(v_po1), Vgpr(v_w), Vgpr(v_o1))
        if cfg.head_dim == 256:
            context.v_fma_f32(Vgpr(v_o2), Vgpr(v_po2), Vgpr(v_w), Vgpr(v_o2))
            context.v_fma_f32(Vgpr(v_o3), Vgpr(v_po3), Vgpr(v_w), Vgpr(v_o3))

        context.s_add_i32(Sgpr(s_split), Sgpr(s_split), 1)
        context.s_branch(lbl("acc_loop"))
        context.label(lbl("acc_loop_end"))

        # Normalize O by 1 / l_glob and store FP16 / BF16
        context.v_rcp_f32(Vgpr(v_inv_l), Vgpr(v_l_glob))
        context.s_nop(0)
        context.v_mov_b32(Vgpr(v_tmp0), 0)
        context.v_cmp_gt_u32(Vgpr(v_l_glob), Vgpr(v_tmp0))
        context.v_cndmask_b32(Vgpr(v_inv_l), 0, Vgpr(v_inv_l))

        context.v_mul_f32(Vgpr(v_o0), Vgpr(v_o0), Vgpr(v_inv_l))
        context.v_mul_f32(Vgpr(v_o1), Vgpr(v_o1), Vgpr(v_inv_l))
        if cfg.head_dim == 256:
            context.v_mul_f32(Vgpr(v_o2), Vgpr(v_o2), Vgpr(v_inv_l))
            context.v_mul_f32(Vgpr(v_o3), Vgpr(v_o3), Vgpr(v_inv_l))

        if cfg.dtype == DataType.FP16:
            context.v_cvt_pkrtz_f16_f32(Vgpr(v_o0), Vgpr(v_o0), Vgpr(v_o1))
            if cfg.head_dim == 256:
                context.v_cvt_pkrtz_f16_f32(Vgpr(v_o1), Vgpr(v_o2), Vgpr(v_o3))
        else:
            context.s_mov_b32(Sgpr(s_perm_bf16), 0x07060302)
            pack_regs = (v_o0, v_o1, v_o2, v_o3) if cfg.head_dim == 256 else (v_o0, v_o1)
            for vr in pack_regs:
                context.v_lshrrev_b32(Vgpr(v_tmp0), 16, Vgpr(vr))
                context.v_and_b32(Vgpr(v_tmp0), 1, Vgpr(v_tmp0))
                context.v_add_u32(Vgpr(v_tmp1), 0x7FFF, Vgpr(v_tmp0))
                context.v_add_u32(Vgpr(vr), Vgpr(vr), Vgpr(v_tmp1))
            context.v_perm_b32(Vgpr(v_o0), Vgpr(v_o1), Vgpr(v_o0), Sgpr(s_perm_bf16))
            if cfg.head_dim == 256:
                context.v_perm_b32(Vgpr(v_o1), Vgpr(v_o3), Vgpr(v_o2), Sgpr(s_perm_bf16))

        if cfg.head_dim == 256:
            context.v_lshlrev_b32(Vgpr(v_po_off), 3, Vgpr(v_tid))
            context.buffer_store_dwordx2(
                VgprRange(v_o0, 2), Vgpr(v_po_off), SgprRange(s_srd_o, 4), 0, 0
            )
        else:
            context.v_lshlrev_b32(Vgpr(v_po_off), 2, Vgpr(v_tid))
            context.s_lshr_b32(Sgpr(s_t1), Sgpr(s_head_dim), 1)
            context.v_cmp_gt_u32(Sgpr(s_t1), Vgpr(v_tid))
            context.v_cndmask_b32(Vgpr(v_po_off), Vgpr(v_oob), Vgpr(v_po_off))
            context.buffer_store_dword(Vgpr(v_o0), Vgpr(v_po_off), SgprRange(s_srd_o, 4), 0, 0)
        context.s_waitcnt(vmcnt=0)
        context.s_endpgm()
        return context.materialize()

    def body() -> str:
        return f"""
.globl {name}
.p2align 8
.type {name},@function
{name}:
{implementation(config)}
.L{name}_end:
    .size {name}, .L{name}_end - {name}
"""

    body_str = body()
    meta.sgpr_count = max(context.sgpr_counter, context.max_sgpr)
    meta.vgpr_count = max(context.vgpr_counter, context.max_vgpr)
    meta.agpr_count = max(context.agpr_counter, context.max_agpr)

    context.content.write(f'\n.amdgcn_target "amdgcn-amd-amdhsa--{arch}"\n.text\n')
    context.content.write(body_str)
    context.content.write(meta.ro_data())
    context.content.write(str(meta))
    return context.content.getvalue(), body_str, meta


def generate_flash_decoding_bundle_asm(
    config: FlashDecodingConfig,
    split_name: str = "fd_split_kv",
    reduce_name: str = "fd_reduce",
) -> Tuple[str, FunctionMeta, FunctionMeta]:
    """Generate consolidated AMDGCN assembly containing both Pass 1 and Pass 2 kernels."""
    split_args = default_fd_paged_split_arguments() if config.paged else default_fd_split_arguments()
    ctx1 = GpuContext()
    _, body1, meta1 = flash_decoding_split_kv(
        ctx1, split_name, config.arch, config, split_args
    )
    ctx2 = GpuContext()
    _, body2, meta2 = flash_decoding_reduce(
        ctx2, reduce_name, config.arch, config, default_fd_reduce_arguments()
    )
    multi_meta = MultiKernelMeta([meta1, meta2])
    asm = (
        f'\n.amdgcn_target "amdgcn-amd-amdhsa--{config.arch}"\n.text\n'
        + body1
        + "\n"
        + body2
        + "\n"
        + multi_meta.ro_data()
        + "\n"
        + str(multi_meta)
    )
    return asm, meta1, meta2


def compile_flash_decoding_bundle(
    output_dir: str,
    config: FlashDecodingConfig,
    prefix: str = "fd",
    split_name: str = "fd_split_kv",
    reduce_name: str = "fd_reduce",
) -> str:
    """Assemble and link both FlashDecoding kernels into a single .co Code Object."""
    os.makedirs(output_dir, exist_ok=True)
    asm, _, _ = generate_flash_decoding_bundle_asm(
        config, split_name=split_name, reduce_name=reduce_name
    )
    s_path = os.path.join(output_dir, f"{prefix}.s")
    o_path = os.path.join(output_dir, f"{prefix}.o")
    co_path = os.path.join(output_dir, f"{prefix}.co")
    with open(s_path, "w", encoding="utf-8") as f:
        f.write(asm)
    res_o = subprocess.run(
        [
            DEFAULT_CLANG_PATH,
            "-x",
            "assembler",
            "-target",
            "amdgcn-amd-amdhsa",
            f"-mcpu={config.arch}",
            "-c",
            s_path,
            "-o",
            o_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res_o.returncode != 0:
        raise RuntimeError(f"clang++ assemble failed:\n{res_o.stderr}")
    res_co = subprocess.run(
        [
            DEFAULT_CLANG_PATH,
            "-target",
            "amdgcn-amd-amdhsa",
            "-shared",
            o_path,
            "-o",
            co_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res_co.returncode != 0:
        raise RuntimeError(f"clang++ link failed:\n{res_co.stderr}")
    return co_path
