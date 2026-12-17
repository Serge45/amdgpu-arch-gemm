from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
import struct
import subprocess
from typing import Dict, List, Tuple

from generator.config import DataType, get_magic_u32
from generator.isa import (
    AccVgpr,
    AccVgprRange,
    DEFAULT_CLANG_PATH,
    FunctionArgument,
    FunctionArgumentList,
    FunctionMeta,
    GpuContext,
    Sgpr,
    SgprRange,
    Vgpr,
    VgprRange,
    gpu_function,
)


@dataclass
class FlashAttentionConfig:
    """Configuration for FlashAttention-2 Forward kernel on CDNA 3 (gfx942)."""

    head_dim: int = 128
    block_r: int = 64
    block_c: int = 64
    dtype: DataType = DataType.FP16
    arch: str = "gfx942"
    q_tiles_per_wave: int = 1
    ping_pong: bool = False

    def __post_init__(self) -> None:
        if self.head_dim not in (64, 128, 256):
            raise ValueError(f"Unsupported head_dim={self.head_dim}, expected 64, 128, or 256")
        if self.q_tiles_per_wave not in (1, 2):
            raise ValueError(f"q_tiles_per_wave must be 1 or 2, got {self.q_tiles_per_wave}")
        if self.block_r % (16 * self.q_tiles_per_wave) != 0 or self.block_r <= 0:
            raise ValueError(
                f"block_r must be a positive multiple of {16 * self.q_tiles_per_wave}, got {self.block_r}"
            )
        if self.block_c % 16 != 0 or self.block_c <= 0:
            raise ValueError(f"block_c must be a positive multiple of 16, got {self.block_c}")
        if self.dtype not in (DataType.FP16, DataType.BF16, DataType.FP8):
            raise ValueError(f"Unsupported dtype={self.dtype}, expected FP16, BF16, or FP8")
        if self.dtype == DataType.FP8 and self.block_c % 32 != 0:
            raise ValueError(f"FP8 requires block_c to be a multiple of 32, got {self.block_c}")
        if self.ping_pong and self.num_waves != 8:
            raise ValueError(
                f"ping_pong requires num_waves == 8, got {self.num_waves}"
            )

    @property
    def num_waves(self) -> int:
        return self.block_r // (16 * self.q_tiles_per_wave)

    @property
    def num_workitems(self) -> int:
        return self.num_waves * 64

    @property
    def use_separate_lds(self) -> bool:
        return (self.dtype == DataType.FP8 and self.block_c <= 64) or self.ping_pong

    @property
    def use_xor_swizzle(self) -> bool:
        return False

    @property
    def lds_stride_bytes(self) -> int:
        if self.dtype == DataType.FP8:
            # +8 bytes (8-byte aligned) shifts every row by 1 bank -> 0 bank conflicts for ds_read_b64
            return self.head_dim + 8
        if self.use_xor_swizzle:
            return self.head_dim * 2
        # +4 elements (8 bytes) shifts every 4 rows by 32 bytes (8 LDS banks) -> 0 bank conflicts
        return (self.head_dim + 4) * 2

    @property
    def vt_lds_stride_bytes(self) -> int:
        if self.dtype == DataType.FP8:
            return self.block_c + 8
        if self.use_xor_swizzle:
            return self.block_c * 2
        # +4 elements (8 bytes) for transposed V_T[D, B_c] -> 0 bank conflicts
        return (self.block_c + 4) * 2

    @property
    def lds_v_offset(self) -> int:
        if self.use_separate_lds:
            return self.block_c * self.lds_stride_bytes
        return 0

    @property
    def lds_usage_bytes(self) -> int:
        if self.use_separate_lds:
            return (
                self.block_c * self.lds_stride_bytes
                + self.head_dim * self.vt_lds_stride_bytes
            )
        return max(
            self.block_c * self.lds_stride_bytes,
            self.head_dim * self.vt_lds_stride_bytes,
        )


def default_fa2_arguments() -> FunctionArgumentList:
    """Standard 72-byte kernarg ABI for FlashAttention-2 Forward."""
    return [
        FunctionArgument("global_buffer", "q", None, 8),
        FunctionArgument("global_buffer", "k", None, 8),
        FunctionArgument("global_buffer", "v", None, 8),
        FunctionArgument("global_buffer", "o", None, 8),
        FunctionArgument("by_value", "seq_q", None, 4),
        FunctionArgument("by_value", "seq_kv", None, 4),
        FunctionArgument("by_value", "num_heads_q", None, 4),
        FunctionArgument("by_value", "num_heads_kv", None, 4),
        FunctionArgument("by_value", "scale_log2e", None, 4),
        FunctionArgument("by_value", "causal", None, 4),
        FunctionArgument("by_value", "window_size", None, 4),
        FunctionArgument("by_value", "causal_offset", None, 4),
        FunctionArgument("by_value", "softcap_log2e", None, 4),
        FunctionArgument("by_value", "two_over_softcap", None, 4),
    ]


def _float_bits(val: float) -> int:
    return int.from_bytes(struct.pack("f", val), "little")


def _emit_lds_ring_mfma(
    context: GpuContext,
    alloc_tmp_vgpr,
    mfma_fn,
    steps: List[Tuple[int, int]],
    lds_base_vgpr: int,
    acc_bases: List[int],
    b_regs: List[int],
    lds_offset_fn,
) -> None:
    """Execute MFMA sequence with a 4-deep ds_read_b64 LDS prefetch ring buffer."""
    ring_depth = min(4, len(steps))
    with alloc_tmp_vgpr(ring_depth * 2) as v_ring_pool:
        v_frags = [VgprRange(v_ring_pool.index + i * 2, 2) for i in range(ring_depth)]
        for i in range(ring_depth):
            a_i, b_i = steps[i]
            context.ds_read_b64(v_frags[i], Vgpr(lds_base_vgpr), lds_offset_fn(a_i, b_i))
        for s_idx, (a_idx, b_idx) in enumerate(steps):
            in_flight_after_this = min(ring_depth - 1, len(steps) - 1 - s_idx)
            context.s_waitcnt(lgkmcnt=in_flight_after_this)
            slot = s_idx & 3
            mfma_fn(
                AccVgprRange(acc_bases[b_idx], 4),
                v_frags[slot],
                VgprRange(b_regs[a_idx], 2),
                AccVgprRange(acc_bases[b_idx], 4),
            )
            if s_idx + ring_depth < len(steps):
                na, nb = steps[s_idx + ring_depth]
                context.ds_read_b64(v_frags[slot], Vgpr(lds_base_vgpr), lds_offset_fn(na, nb))


def _emit_lds_ring_mfma_multi_q(
    context: GpuContext,
    alloc_tmp_vgpr,
    mfma_fn,
    steps: List[Tuple[int, int]],
    lds_base_vgpr: int,
    acc_bases_list: List[List[int]],
    b_regs_list: List[List[int]],
    lds_offset_fn,
    ring_vgpr_base: int | None = None,
    lds_xor_fn=None,
    alloc_tmp_sgpr=None,
) -> None:
    """Execute multi-Q-tile MFMA sequence sharing each 4-deep ds_read_b64 LDS prefetch."""
    ring_depth = min(4, len(steps))

    def emit_read(v_dst: VgprRange, a_i: int, b_i: int, v_swiz: Vgpr | None) -> None:
        const_off = lds_offset_fn(a_i, b_i)
        if lds_xor_fn is None:
            context.ds_read_b64(v_dst, Vgpr(lds_base_vgpr), const_off)
            return
        xor_mask = lds_xor_fn(a_i, b_i)
        if xor_mask == 0:
            context.ds_read_b64(v_dst, Vgpr(lds_base_vgpr), const_off)
            return
        assert v_swiz is not None
        if xor_mask <= 64:
            context.v_xor_b32(v_swiz, Vgpr(lds_base_vgpr), xor_mask)
        else:
            assert alloc_tmp_sgpr is not None
            with alloc_tmp_sgpr(1) as s_xor:
                context.s_mov_b32(s_xor, xor_mask)
                context.v_xor_b32(v_swiz, Vgpr(lds_base_vgpr), s_xor)
        context.ds_read_b64(v_dst, v_swiz, const_off)

    def emit_body(v_frags: List[VgprRange], v_swiz: Vgpr | None) -> None:
        for i in range(ring_depth):
            a_i, b_i = steps[i]
            emit_read(v_frags[i], a_i, b_i, v_swiz)
        for s_idx, (a_idx, b_idx) in enumerate(steps):
            in_flight_after_this = min(ring_depth - 1, len(steps) - 1 - s_idx)
            context.s_waitcnt(lgkmcnt=in_flight_after_this)
            slot = s_idx & 3
            for qt in range(len(acc_bases_list)):
                mfma_fn(
                    AccVgprRange(acc_bases_list[qt][b_idx], 4),
                    v_frags[slot],
                    VgprRange(b_regs_list[qt][a_idx], 2),
                    AccVgprRange(acc_bases_list[qt][b_idx], 4),
                )
            if s_idx + ring_depth < len(steps):
                na, nb = steps[s_idx + ring_depth]
                emit_read(v_frags[slot], na, nb, v_swiz)

    if ring_vgpr_base is not None:
        v_frags = [VgprRange(ring_vgpr_base + i * 2, 2) for i in range(ring_depth)]
        if lds_xor_fn is not None:
            v_swiz = Vgpr(ring_vgpr_base + ring_depth * 2)
            emit_body(v_frags, v_swiz)
        else:
            emit_body(v_frags, None)
    else:
        with alloc_tmp_vgpr(ring_depth * 2 + (1 if lds_xor_fn is not None else 0)) as v_ring_pool:
            v_frags = [VgprRange(v_ring_pool.index + i * 2, 2) for i in range(ring_depth)]
            v_swiz = Vgpr(v_ring_pool.index + ring_depth * 2) if lds_xor_fn is not None else None
            emit_body(v_frags, v_swiz)


@gpu_function
def flash_attention_fwd(
    context: GpuContext,
    name: str,
    arch: str,
    config: FlashAttentionConfig,
    arguments: FunctionArgumentList,
) -> str:
    """
    Zero-Transpose Register-Resident FlashAttention-2 Forward kernel (gfx942).

    Layout: Q, O = [B, H_q, S_q, D]; K, V = [B, H_kv, S_kv, D], contiguous in D.
    Grid: (H_q, B, cdiv(S_q, block_r)).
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

    def header():
        return f"""
.amdgcn_target "amdgcn-amd-amdhsa--{arch}"
.text
"""

    def implementation(cfg: FlashAttentionConfig):
        lbl = lambda s: f".L_{name}_{s}"
        q_tiles = cfg.q_tiles_per_wave
        num_d_blks = cfg.head_dim // 16
        num_c_blks = cfg.block_c // 16
        mfma_fn = context.mfma_inst((16, 16, 1, 16), dtype=cfg.dtype, b_dtype=cfg.dtype)

        # Reserve system SGPRs: s[0:1]=kernarg, s[2]=wg_id_x (h_q), s[3]=wg_id_y (b), s[4]=wg_id_z (q_blk)
        s_kv_start = 5
        s_q_block_end = 6
        s_h_kv = 7
        s_q_block_start = 8
        s_kv_limit = 9
        s_kv_next = 10
        s_kernargs = 12  # 4-aligned for s_load_dwordx4
        context.sgpr_counter = s_kernargs + 18  # 72 bytes = 18 dwords

        s_seq_q = s_kernargs + 8
        s_seq_kv = s_kernargs + 9
        s_num_hq = s_kernargs + 10
        s_num_hkv = s_kernargs + 11
        s_scale_log2e = s_kernargs + 12
        s_causal = s_kernargs + 13
        s_window_size = s_kernargs + 14
        s_causal_offset = s_kernargs + 15
        s_softcap_log2e = s_kernargs + 16
        s_two_over_cap = s_kernargs + 17

        s_srd_q = ((context.sgpr_counter + 3) // 4) * 4
        context.sgpr_counter = s_srd_q + 4
        s_srd_k = context.sgpr_counter
        context.sgpr_counter += 4
        s_srd_v = context.sgpr_counter
        context.sgpr_counter += 4
        s_srd_o = context.sgpr_counter
        context.sgpr_counter += 4
        s_neg_inf = context.sgpr_counter
        context.sgpr_counter += 1
        s_lds_stride = context.sgpr_counter
        context.sgpr_counter += 1
        s_head_dim = context.sgpr_counter
        context.sgpr_counter += 1
        s_wid = context.sgpr_counter
        context.sgpr_counter += 1
        s_q_abs_start = context.sgpr_counter
        context.sgpr_counter += 1
        s_q_abs_end = context.sgpr_counter
        context.sgpr_counter += 1
        context.max_sgpr = max(context.max_sgpr, context.sgpr_counter)

        # VGPR allocations (v[0] = t_id)
        context.vgpr_counter = 1
        v_tid = 0
        v_wid = context.vgpr_counter; context.vgpr_counter += 1
        v_lane = context.vgpr_counter; context.vgpr_counter += 1
        v_q_local = context.vgpr_counter; context.vgpr_counter += 1
        v_k_grp = context.vgpr_counter; context.vgpr_counter += 1
        v_q_global_list = [context.vgpr_counter + i for i in range(q_tiles)]
        context.vgpr_counter += q_tiles
        v_perm16 = context.vgpr_counter; context.vgpr_counter += 1
        v_perm32 = context.vgpr_counter; context.vgpr_counter += 1
        v_m_list = [context.vgpr_counter + i for i in range(q_tiles)]
        context.vgpr_counter += q_tiles
        v_l_list = [context.vgpr_counter + i for i in range(q_tiles)]
        context.vgpr_counter += q_tiles
        v_lds_k_read = context.vgpr_counter; context.vgpr_counter += 1
        v_lds_v_base = context.vgpr_counter; context.vgpr_counter += 1

        # Compact cooperative KV indexing (4 VGPRs -> v[0..15], naturally even-aligned)
        v_kv_row0 = context.vgpr_counter; context.vgpr_counter += 1
        v_kv_col_elem = context.vgpr_counter; context.vgpr_counter += 1
        v_kv_lds_off = context.vgpr_counter; context.vgpr_counter += 1
        v_vt_lds_off = context.vgpr_counter; context.vgpr_counter += 1

        # Q resident in VGPRs: q_tiles * num_d_blks * 2 VGPRs (even-aligned)
        if context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        v_q_reg_list = []
        for _ in range(q_tiles):
            regs = []
            for _ in range(num_d_blks):
                base = context.vgpr_counter
                context.vgpr_counter += 2
                regs.append(base)
            v_q_reg_list.append(regs)

        # Packed P^T in VGPRs: q_tiles * num_c_blks * 2 VGPRs
        v_p_pack_list = []
        for _ in range(q_tiles):
            regs = []
            for _ in range(num_c_blks):
                base = context.vgpr_counter
                context.vgpr_counter += 2
                regs.append(base)
            v_p_pack_list.append(regs)

        # Cooperative K/V load buffer: chunks per thread * 2 VGPRs (even-aligned)
        active_kv_waves = 4 if cfg.ping_pong else cfg.num_waves
        eff_workitems = active_kv_waves * 64
        total_kv_chunks = (cfg.block_c * cfg.head_dim) // 4
        chunks_per_thread = (total_kv_chunks + eff_workitems - 1) // eff_workitems
        v_kv_buf = []
        for _ in range(chunks_per_thread):
            v_kv_buf.append(context.vgpr_counter); context.vgpr_counter += 2

        # Scratch for softmax S^T values (shared across Q tiles): num_c_blks * 4 VGPRs
        v_s_vals = []
        for _ in range(num_c_blks):
            base = context.vgpr_counter
            context.vgpr_counter += 4
            v_s_vals.append(base)

        # AGPRs: O_acc (q_tiles * num_d_blks * 4) + S_acc (q_tiles * num_c_blks * 4)
        a_o_acc_list = []
        for _ in range(q_tiles):
            accs = []
            for _ in range(num_d_blks):
                base = context.agpr_counter
                context.agpr_counter += 4
                accs.append(base)
            a_o_acc_list.append(accs)
        a_s_acc_list = []
        for _ in range(q_tiles):
            accs = []
            for _ in range(num_c_blks):
                base = context.agpr_counter
                context.agpr_counter += 4
                accs.append(base)
            a_s_acc_list.append(accs)
        context.max_agpr = max(context.max_agpr, context.agpr_counter)

        # 1. Load kernargs
        context.comment("Load FA2 kernargs (64 bytes)")
        context.s_mov_b32(Sgpr(s_neg_inf), _float_bits(-1e30))
        context.s_mov_b32(Sgpr(s_lds_stride), cfg.lds_stride_bytes)
        context.s_mov_b32(Sgpr(s_head_dim), cfg.head_dim)
        context.s_load_dwordx4(SgprRange(s_kernargs, 4), SgprRange(0, 2), 0)
        context.s_load_dwordx4(SgprRange(s_kernargs + 4, 4), SgprRange(0, 2), 16)
        context.s_load_dwordx4(SgprRange(s_kernargs + 8, 4), SgprRange(0, 2), 32)
        context.s_load_dwordx4(SgprRange(s_kernargs + 12, 4), SgprRange(0, 2), 48)
        context.s_load_dwordx2(SgprRange(s_kernargs + 16, 2), SgprRange(0, 2), 64)
        context.s_waitcnt(lgkmcnt=0)

        # 2. Compute batch/head SRDs (supports GQA: h_kv = h_q // (H_q // H_kv))
        context.comment("Setup SRDs for Q, K, V, O with batch+head offset")
        with alloc_tmp_sgpr(4) as stmp_q:
            s_gqa_ratio, s_rem, s_lo, s_hi = stmp_q.split(1)
            # gqa_ratio = H_q / H_kv
            context.s_div_u32(s_gqa_ratio, s_rem, Sgpr(s_num_hq), Sgpr(s_num_hkv), label_prefix=lbl("gqa_ratio_"))
            # h_kv = wg_id_x / gqa_ratio
            context.s_div_u32(Sgpr(s_h_kv), s_rem, Sgpr(2), s_gqa_ratio, label_prefix=lbl("gqa_hkv_"))

            # Q/O head index = wg_id_y * H_q + wg_id_x; head_bytes = seq_q * head_dim * 2
            s_head_idx = s_gqa_ratio
            s_head_bytes = s_rem
            context.s_mul_i32(s_head_idx, Sgpr(3), Sgpr(s_num_hq))
            context.s_add_i32(s_head_idx, s_head_idx, Sgpr(2))
            context.s_mul_i32(s_head_bytes, Sgpr(s_seq_q), cfg.head_dim * 2)
            context.s_mul_i32(s_lo, s_head_idx, s_head_bytes)
            context.s_mul_hi_u32(s_hi, s_head_idx, s_head_bytes)

            for srd_dst, ptr_src in ((s_srd_q, s_kernargs), (s_srd_o, s_kernargs + 6)):
                context.s_add_u32(Sgpr(srd_dst), Sgpr(ptr_src), s_lo)
                context.s_addc_u32(Sgpr(srd_dst + 1), Sgpr(ptr_src + 1), s_hi)
                context.s_mov_b32(Sgpr(srd_dst + 2), s_head_bytes)
                context.s_mov_b32(Sgpr(srd_dst + 3), 0x20000)

            # K/V head index = wg_id_y * H_kv + h_kv; head_bytes = seq_kv * head_dim * 2
            context.s_mul_i32(s_head_idx, Sgpr(3), Sgpr(s_num_hkv))
            context.s_add_i32(s_head_idx, s_head_idx, Sgpr(s_h_kv))
            context.s_mul_i32(s_head_bytes, Sgpr(s_seq_kv), cfg.head_dim * 2)
            context.s_mul_i32(s_lo, s_head_idx, s_head_bytes)
            context.s_mul_hi_u32(s_hi, s_head_idx, s_head_bytes)

            for srd_dst, ptr_src in ((s_srd_k, s_kernargs + 2), (s_srd_v, s_kernargs + 4)):
                context.s_add_u32(Sgpr(srd_dst), Sgpr(ptr_src), s_lo)
                context.s_addc_u32(Sgpr(srd_dst + 1), Sgpr(ptr_src + 1), s_hi)
                context.s_mov_b32(Sgpr(srd_dst + 2), s_head_bytes)
                context.s_mov_b32(Sgpr(srd_dst + 3), 0x20000)

        # 3. Wave & lane coordinates
        context.v_lshrrev_b32(Vgpr(v_wid), 6, Vgpr(v_tid))
        context.v_and_b32(Vgpr(v_lane), 63, Vgpr(v_tid))
        context.v_and_b32(Vgpr(v_q_local), 15, Vgpr(v_lane))
        context.v_lshrrev_b32(Vgpr(v_k_grp), 4, Vgpr(v_lane))
        context.v_lshlrev_b32(Vgpr(v_k_grp), 2, Vgpr(v_k_grp))

        # q_global = q_blk_id * B_r + w_id * 16 + q_local
        # When causal != 0, reverse wg_id_z (heaviest last-row blocks first) to eliminate tail-wave imbalance
        with alloc_tmp_sgpr(2) as stmp_qblk:
            s_q_blk_id, s_num_q_blks = stmp_qblk.split(1)
            context.s_mov_b32(s_q_blk_id, Sgpr(4))
            context.s_cmp_eq_u32(Sgpr(s_causal), 0)
            context.s_cbranch_scc1(lbl("q_blk_linear"))
            log2_br = int(math.log2(cfg.block_r))
            context.s_add_i32(s_num_q_blks, Sgpr(s_seq_q), cfg.block_r - 1)
            context.s_lshr_b32(s_num_q_blks, s_num_q_blks, log2_br)
            context.s_sub_i32(s_num_q_blks, s_num_q_blks, 1)
            context.s_sub_i32(s_q_blk_id, s_num_q_blks, Sgpr(4))
            context.label(lbl("q_blk_linear"))
            context.s_mul_i32(Sgpr(s_q_block_start), s_q_blk_id, cfg.block_r)
        context.s_add_i32(Sgpr(s_q_block_end), Sgpr(s_q_block_start), cfg.block_r)
        context.s_add_i32(Sgpr(s_q_abs_start), Sgpr(s_q_block_start), Sgpr(s_causal_offset))
        context.s_add_i32(Sgpr(s_q_abs_end), Sgpr(s_q_block_end), Sgpr(s_causal_offset))
        q_wave_shift = 4 if q_tiles == 1 else 5
        context.v_lshlrev_b32(Vgpr(v_q_global_list[0]), q_wave_shift, Vgpr(v_wid))
        context.v_add_u32(Vgpr(v_q_global_list[0]), Vgpr(v_q_global_list[0]), Vgpr(v_q_local))
        context.v_add_u32(Vgpr(v_q_global_list[0]), Vgpr(v_q_global_list[0]), Sgpr(s_q_block_start))
        if q_tiles == 2:
            context.v_add_u32(Vgpr(v_q_global_list[1]), Vgpr(v_q_global_list[0]), 16)

        # Permute addresses for 4-way cross-lane reduction (lane ^ 16, lane ^ 32)
        context.v_xor_b32(Vgpr(v_perm16), Vgpr(v_lane), 16)
        context.v_lshlrev_b32(Vgpr(v_perm16), 2, Vgpr(v_perm16))
        context.v_xor_b32(Vgpr(v_perm32), Vgpr(v_lane), 32)
        context.v_lshlrev_b32(Vgpr(v_perm32), 2, Vgpr(v_perm32))
        context.v_readfirstlane_b32(Sgpr(s_wid), Vgpr(v_wid))

        # Precompute LDS read offsets for K (MFMA1) and V_T (MFMA2)
        if cfg.use_xor_swizzle:
            with alloc_tmp_vgpr(2) as vtmp_sw:
                v_tmp, v_sw_row = vtmp_sw.split(1)
                context.v_lshlrev_b32(v_sw_row, 3, Vgpr(v_q_local))
                context.v_lshlrev_b32(v_tmp, 1, Vgpr(v_k_grp))
                context.v_xor_b32(v_tmp, v_tmp, v_sw_row)
                context.v_mul_lo_u32(Vgpr(v_lds_k_read), Vgpr(v_q_local), Sgpr(s_lds_stride))
                context.v_add_u32(Vgpr(v_lds_k_read), Vgpr(v_lds_k_read), v_tmp)

                with alloc_tmp_sgpr(1) as s_vt_stride:
                    context.s_mov_b32(s_vt_stride, cfg.vt_lds_stride_bytes)
                    context.v_mul_lo_u32(Vgpr(v_lds_v_base), Vgpr(v_q_local), s_vt_stride)
                    context.v_add_u32(Vgpr(v_lds_v_base), Vgpr(v_lds_v_base), v_tmp)
                    if cfg.lds_v_offset > 0:
                        context.s_mov_b32(s_vt_stride, cfg.lds_v_offset)
                        context.v_add_u32(Vgpr(v_lds_v_base), Vgpr(v_lds_v_base), s_vt_stride)
        else:
            # K_lds[row=q_local, col=k_grp]: byte_off = q_local * lds_stride + k_grp * 2
            with alloc_tmp_vgpr(1) as v_tmp:
                context.v_mul_lo_u32(Vgpr(v_lds_k_read), Vgpr(v_q_local), Sgpr(s_lds_stride))
                context.v_lshlrev_b32(v_tmp, 1, Vgpr(v_k_grp))
                context.v_add_u32(Vgpr(v_lds_k_read), Vgpr(v_lds_k_read), v_tmp)

                # V_T_lds[row=q_local (d), col=k_grp (k)]: byte_off = q_local * vt_lds_stride + k_grp * 2
                with alloc_tmp_sgpr(1) as s_vt_stride:
                    context.s_mov_b32(s_vt_stride, cfg.vt_lds_stride_bytes)
                    context.v_mul_lo_u32(Vgpr(v_lds_v_base), Vgpr(v_q_local), s_vt_stride)
                    context.v_add_u32(Vgpr(v_lds_v_base), Vgpr(v_lds_v_base), v_tmp)
                    if cfg.lds_v_offset > 0:
                        context.s_mov_b32(s_vt_stride, cfg.lds_v_offset)
                        context.v_add_u32(Vgpr(v_lds_v_base), Vgpr(v_lds_v_base), s_vt_stride)

        # 4. Load Q into v_q_reg_list[qt][d_blk][0:1]
        context.comment("Load Q tile into VGPRs")
        with alloc_tmp_vgpr(2) as vtmp_pair:
            v_off, v_oob = vtmp_pair.split(1)
            context.v_mov_b32(v_oob, 0x7FFFFFFF)
            for qt in range(q_tiles):
                for d_blk in range(num_d_blks):
                    context.v_mul_lo_u32(v_off, Vgpr(v_q_global_list[qt]), Sgpr(s_head_dim))
                    context.v_add_u32(v_off, v_off, Vgpr(v_k_grp))
                    if d_blk > 0:
                        d_off = d_blk * 16
                        if d_off <= 64:
                            context.v_add_u32(v_off, v_off, d_off)
                        else:
                            with alloc_tmp_sgpr(1) as s_d_off:
                                context.s_mov_b32(s_d_off, d_off)
                                context.v_add_u32(v_off, v_off, s_d_off)
                    context.v_lshlrev_b32(v_off, 1, v_off)
                    context.v_cmp_gt_u32(Sgpr(s_seq_q), Vgpr(v_q_global_list[qt]))
                    context.v_cndmask_b32(v_off, v_oob, v_off)
                    context.buffer_load_dwordx2(
                        VgprRange(v_q_reg_list[qt][d_blk], 2),
                        v_off,
                        SgprRange(s_srd_q, 4),
                        0,
                        0,
                    )
        context.s_waitcnt(vmcnt=0)

        # Precompute quad-row cooperative K/V base coordinates (row0, col_elem, lds_off, vt_lds_off)
        chunks_per_row = cfg.head_dim // 4
        log2_cpr = int(math.log2(chunks_per_row))
        num_col_groups = eff_workitems // chunks_per_row
        num_row_quads = cfg.block_c // 4
        assert num_row_quads % num_col_groups == 0
        quads_per_thread = num_row_quads // num_col_groups
        assert quads_per_thread * 4 == chunks_per_thread

        context.v_lshrrev_b32(Vgpr(v_kv_row0), log2_cpr, Vgpr(v_tid))
        context.v_lshlrev_b32(Vgpr(v_kv_row0), 2, Vgpr(v_kv_row0))  # grp_id * 4
        context.v_and_b32(Vgpr(v_kv_col_elem), chunks_per_row - 1, Vgpr(v_tid))
        context.v_lshlrev_b32(Vgpr(v_kv_col_elem), 2, Vgpr(v_kv_col_elem))
        if cfg.use_xor_swizzle:
            with alloc_tmp_vgpr(2) as vtmp_sw:
                v_tmp, v_sw = vtmp_sw.split(1)
                context.v_mul_lo_u32(Vgpr(v_kv_lds_off), Vgpr(v_kv_row0), Sgpr(s_lds_stride))
                context.v_and_b32(v_sw, 15, Vgpr(v_kv_row0))
                context.v_lshlrev_b32(v_sw, 3, v_sw)
                context.v_lshlrev_b32(v_tmp, 1, Vgpr(v_kv_col_elem))
                context.v_xor_b32(v_tmp, v_tmp, v_sw)
                context.v_add_u32(Vgpr(v_kv_lds_off), Vgpr(v_kv_lds_off), v_tmp)

                with alloc_tmp_sgpr(1) as s_vt_stride:
                    context.s_mov_b32(s_vt_stride, cfg.vt_lds_stride_bytes)
                    context.v_mul_lo_u32(Vgpr(v_vt_lds_off), Vgpr(v_kv_col_elem), s_vt_stride)
                    if cfg.lds_v_offset > 0:
                        context.s_mov_b32(s_vt_stride, cfg.lds_v_offset)
                        context.v_add_u32(Vgpr(v_vt_lds_off), Vgpr(v_vt_lds_off), s_vt_stride)
                context.v_and_b32(v_sw, 15, Vgpr(v_kv_col_elem))
                context.v_lshlrev_b32(v_sw, 3, v_sw)
                context.v_lshlrev_b32(v_tmp, 1, Vgpr(v_kv_row0))
                context.v_xor_b32(v_tmp, v_tmp, v_sw)
                context.v_add_u32(Vgpr(v_vt_lds_off), Vgpr(v_vt_lds_off), v_tmp)
        else:
            with alloc_tmp_vgpr(1) as v_tmp:
                context.v_mul_lo_u32(Vgpr(v_kv_lds_off), Vgpr(v_kv_row0), Sgpr(s_lds_stride))
                context.v_lshlrev_b32(v_tmp, 1, Vgpr(v_kv_col_elem))
                context.v_add_u32(Vgpr(v_kv_lds_off), Vgpr(v_kv_lds_off), v_tmp)

                with alloc_tmp_sgpr(1) as s_vt_stride:
                    context.s_mov_b32(s_vt_stride, cfg.vt_lds_stride_bytes)
                    context.v_mul_lo_u32(Vgpr(v_vt_lds_off), Vgpr(v_kv_col_elem), s_vt_stride)
                    if cfg.lds_v_offset > 0:
                        context.s_mov_b32(s_vt_stride, cfg.lds_v_offset)
                        context.v_add_u32(Vgpr(v_vt_lds_off), Vgpr(v_vt_lds_off), s_vt_stride)
                context.v_lshlrev_b32(v_tmp, 1, Vgpr(v_kv_row0))
                context.v_add_u32(Vgpr(v_vt_lds_off), Vgpr(v_vt_lds_off), v_tmp)

        # 5. Initialize O_acc = 0, m = -1e20, l = 0
        # Reuse v_kv_row0 as precomputed byte offset: (v_kv_row0 * head_dim + v_kv_col_elem) * 2
        context.v_mul_lo_u32(Vgpr(v_kv_row0), Vgpr(v_kv_row0), Sgpr(s_head_dim))
        context.v_add_u32(Vgpr(v_kv_row0), Vgpr(v_kv_row0), Vgpr(v_kv_col_elem))
        context.v_lshlrev_b32(Vgpr(v_kv_row0), 1, Vgpr(v_kv_row0))

        for qt in range(q_tiles):
            for base in a_o_acc_list[qt]:
                for r in range(4):
                    context.v_accvgpr_write_b32(AccVgpr(base + r), 0)
            context.v_mov_b32(Vgpr(v_m_list[qt]), _float_bits(-1e20))
            context.v_mov_b32(Vgpr(v_l_list[qt]), 0)

        skip_counter = [0]

        def emit_global_load_kv(srd_base: int, s_kv_pos: int) -> None:
            skip_lbl = None
            if active_kv_waves < cfg.num_waves:
                skip_counter[0] += 1
                skip_lbl = lbl(f"skip_gkv_{skip_counter[0]}")
                context.s_cmp_lt_u32(Sgpr(s_wid), active_kv_waves)
                context.s_cbranch_scc0(skip_lbl)
            with alloc_tmp_vgpr(1) as v_goff_cur, alloc_tmp_sgpr(3) as stmp_kv:
                s_row_bytes, s_kv_byte, s_q_stride = stmp_kv.split(1)
                context.s_mov_b32(s_row_bytes, cfg.head_dim * 2)
                context.s_mul_i32(s_kv_byte, Sgpr(s_kv_pos), s_row_bytes)
                q_stride_bytes = num_col_groups * 4 * cfg.head_dim * 2
                context.s_mov_b32(s_q_stride, q_stride_bytes)
                for q in range(quads_per_thread):
                    if q > 0:
                        context.s_add_u32(s_kv_byte, s_kv_byte, s_q_stride)
                    context.v_add_u32(v_goff_cur, Vgpr(v_kv_row0), s_kv_byte)
                    for r in range(4):
                        ch = q * 4 + r
                        if r > 0:
                            context.v_add_u32(v_goff_cur, v_goff_cur, s_row_bytes)
                        context.buffer_load_dwordx2(
                            VgprRange(v_kv_buf[ch], 2),
                            v_goff_cur,
                            SgprRange(srd_base, 4),
                            0,
                            0,
                        )
            if skip_lbl is not None:
                context.label(skip_lbl)

        def emit_lds_write_k() -> None:
            skip_lbl = None
            if active_kv_waves < cfg.num_waves:
                skip_counter[0] += 1
                skip_lbl = lbl(f"skip_ldsk_{skip_counter[0]}")
                context.s_cmp_lt_u32(Sgpr(s_wid), active_kv_waves)
                context.s_cbranch_scc0(skip_lbl)
            context.s_waitcnt(vmcnt=0)
            if cfg.use_xor_swizzle:
                with alloc_tmp_vgpr(1) as v_sw_k:
                    for q in range(quads_per_thread):
                        for r in range(4):
                            ch = q * 4 + r
                            lds_const_off = (q * num_col_groups * 4 + r) * cfg.lds_stride_bytes
                            if r == 0:
                                addr_vgpr = Vgpr(v_kv_lds_off)
                            else:
                                context.v_xor_b32(v_sw_k, Vgpr(v_kv_lds_off), r << 3)
                                addr_vgpr = v_sw_k
                            context.ds_write_b64(
                                addr_vgpr, VgprRange(v_kv_buf[ch], 2), lds_const_off
                            )
            else:
                for q in range(quads_per_thread):
                    for r in range(4):
                        ch = q * 4 + r
                        lds_const_off = (q * num_col_groups * 4 + r) * cfg.lds_stride_bytes
                        context.ds_write_b64(
                            Vgpr(v_kv_lds_off), VgprRange(v_kv_buf[ch], 2), lds_const_off
                        )
            context.s_waitcnt(lgkmcnt=0)
            if skip_lbl is not None:
                context.label(skip_lbl)
            context.s_barrier()

        def emit_lds_write_v_transposed(do_barrier: bool = True) -> None:
            skip_lbl = None
            if active_kv_waves < cfg.num_waves:
                skip_counter[0] += 1
                skip_lbl = lbl(f"skip_ldsv_{skip_counter[0]}")
                context.s_cmp_lt_u32(Sgpr(s_wid), active_kv_waves)
                context.s_cbranch_scc0(skip_lbl)
            context.s_waitcnt(vmcnt=0)
            with alloc_tmp_sgpr(2) as stmp_perm:
                s_p_lo, s_p_hi = stmp_perm.split(1)
                context.s_mov_b32(s_p_lo, 0x05040100)
                context.s_mov_b32(s_p_hi, 0x07060302)
                def emit_vt_body_bf16(t_regs: list[Vgpr], v_sw_vt: Vgpr | None) -> None:
                    for q in range(quads_per_thread):
                        r0_lo, r0_hi = Vgpr(v_kv_buf[q * 4]), Vgpr(v_kv_buf[q * 4] + 1)
                        r1_lo, r1_hi = Vgpr(v_kv_buf[q * 4 + 1]), Vgpr(v_kv_buf[q * 4 + 1] + 1)
                        r2_lo, r2_hi = Vgpr(v_kv_buf[q * 4 + 2]), Vgpr(v_kv_buf[q * 4 + 2] + 1)
                        r3_lo, r3_hi = Vgpr(v_kv_buf[q * 4 + 3]), Vgpr(v_kv_buf[q * 4 + 3] + 1)
                        if q == 1:
                            # v_kv_buf[0..3] (quad 0) are already dead; use them to avoid lgkmcnt(0) stall
                            dst = [Vgpr(v_kv_buf[i] + j) for i in range(4) for j in range(2)]
                        else:
                            if q >= 2:
                                context.s_waitcnt(lgkmcnt=0)
                            dst = t_regs
                        context.v_perm_b32(dst[0], r1_lo, r0_lo, s_p_lo)
                        context.v_perm_b32(dst[1], r3_lo, r2_lo, s_p_lo)
                        context.v_perm_b32(dst[2], r1_lo, r0_lo, s_p_hi)
                        context.v_perm_b32(dst[3], r3_lo, r2_lo, s_p_hi)
                        context.v_perm_b32(dst[4], r1_hi, r0_hi, s_p_lo)
                        context.v_perm_b32(dst[5], r3_hi, r2_hi, s_p_lo)
                        context.v_perm_b32(dst[6], r1_hi, r0_hi, s_p_hi)
                        context.v_perm_b32(dst[7], r3_hi, r2_hi, s_p_hi)
                        q_col_off = q * num_col_groups * 4 * 2
                        if cfg.use_xor_swizzle:
                            assert v_sw_vt is not None
                            for c in range(4):
                                xor_mask = q_col_off ^ (c << 3)
                                const_off = c * cfg.vt_lds_stride_bytes
                                if xor_mask == 0:
                                    addr_vgpr = Vgpr(v_vt_lds_off)
                                elif xor_mask <= 64:
                                    context.v_xor_b32(v_sw_vt, Vgpr(v_vt_lds_off), xor_mask)
                                    addr_vgpr = v_sw_vt
                                else:
                                    with alloc_tmp_sgpr(1) as s_xor_m:
                                        context.s_mov_b32(s_xor_m, xor_mask)
                                        context.v_xor_b32(v_sw_vt, Vgpr(v_vt_lds_off), s_xor_m)
                                    addr_vgpr = v_sw_vt
                                context.ds_write_b64(
                                    addr_vgpr,
                                    VgprRange(dst[c * 2].index, 2),
                                    const_off,
                                )
                        else:
                            for c in range(4):
                                const_off = c * cfg.vt_lds_stride_bytes + q_col_off
                                context.ds_write_b64(
                                    Vgpr(v_vt_lds_off),
                                    VgprRange(dst[c * 2].index, 2),
                                    const_off,
                                )

                if cfg.use_separate_lds and num_c_blks * 4 >= 9:
                    emit_vt_body_bf16(
                        [Vgpr(v_s_vals[0] + i) for i in range(8)],
                        Vgpr(v_s_vals[0] + 8) if cfg.use_xor_swizzle else None,
                    )
                else:
                    with alloc_tmp_vgpr(8 + (1 if cfg.use_xor_swizzle else 0)) as vtmp_oct:
                        v_all = vtmp_oct.split(1)
                        emit_vt_body_bf16(
                            v_all[:8], v_all[8] if cfg.use_xor_swizzle else None
                        )
            context.s_waitcnt(lgkmcnt=0)
            if skip_lbl is not None:
                context.label(skip_lbl)
            if do_barrier:
                context.s_barrier()

        # 6. KV Block Loop with Global-Memory Prefetch Overlap
        # s_kv_limit = min(seq_kv, q_abs_end) if causal != 0 else seq_kv
        context.s_mov_b32(Sgpr(s_kv_limit), Sgpr(s_seq_kv))
        context.s_cmp_eq_u32(Sgpr(s_causal), 0)
        context.s_cbranch_scc1(lbl("kv_limit_ready"))
        context.s_cmp_lt_u32(Sgpr(s_seq_kv), Sgpr(s_q_abs_end))
        context.s_cselect_b32(Sgpr(s_kv_limit), Sgpr(s_seq_kv), Sgpr(s_q_abs_end))
        context.label(lbl("kv_limit_ready"))

        context.s_mov_b32(Sgpr(s_kv_start), 0)
        context.s_cmp_eq_u32(Sgpr(s_window_size), 0)
        context.s_cbranch_scc1(lbl("kv_start_ready"))
        context.s_cmp_ge_u32(Sgpr(s_q_abs_start), Sgpr(s_window_size))
        context.s_cbranch_scc0(lbl("kv_start_ready"))
        context.s_sub_i32(Sgpr(s_kv_start), Sgpr(s_q_abs_start), Sgpr(s_window_size))
        context.s_add_i32(Sgpr(s_kv_start), Sgpr(s_kv_start), 1)
        log2_bc = int(math.log2(cfg.block_c))
        context.s_lshr_b32(Sgpr(s_kv_start), Sgpr(s_kv_start), log2_bc)
        context.s_lshl_b32(Sgpr(s_kv_start), Sgpr(s_kv_start), log2_bc)
        context.label(lbl("kv_start_ready"))
        context.s_cmp_lt_u32(Sgpr(s_kv_start), Sgpr(s_kv_limit))
        context.s_cbranch_scc0(lbl("kv_loop_end"))

        context.comment("Prefetch initial K block from global memory")
        emit_global_load_kv(s_srd_k, s_kv_start)

        context.label(lbl("kv_loop"))

        # Drain K -> LDS, then issue async V global load to overlap with MFMA1 + Softmax
        context.comment("Write K to LDS and prefetch V")
        emit_lds_write_k()
        emit_global_load_kv(s_srd_v, s_kv_start)

        if cfg.ping_pong:
            # Group B (wid >= 4) waits at B2 while Group A (wid < 4) runs MFMA1
            context.s_cmp_lt_u32(Sgpr(s_wid), 4)
            context.s_cbranch_scc1(lbl("pp_a_mfma1"))
            context.s_barrier()
            context.label(lbl("pp_a_mfma1"))

        # MFMA1: S^T = K @ Q^T (4-deep LDS prefetch ring buffer)
        context.comment("MFMA1: S^T = K @ Q^T (4-deep LDS ring)")
        for qt in range(q_tiles):
            for c_blk in range(num_c_blks):
                for r in range(4):
                    context.v_accvgpr_write_b32(AccVgpr(a_s_acc_list[qt][c_blk] + r), 0)
        mfma1_steps = [
            (d_blk, c_blk)
            for d_blk in range(num_d_blks)
            for c_blk in range(num_c_blks)
        ]
        context.s_setprio(1)
        _emit_lds_ring_mfma_multi_q(
            context,
            alloc_tmp_vgpr,
            mfma_fn,
            mfma1_steps,
            v_lds_k_read,
            a_s_acc_list,
            v_q_reg_list,
            (lambda d_blk, c_blk: c_blk * 16 * cfg.lds_stride_bytes)
            if cfg.use_xor_swizzle
            else (lambda d_blk, c_blk: c_blk * 16 * cfg.lds_stride_bytes + d_blk * 16 * 2),
            ring_vgpr_base=v_s_vals[0] if num_c_blks >= 2 else None,
            lds_xor_fn=(lambda d_blk, c_blk: d_blk * 32) if cfg.use_xor_swizzle else None,
            alloc_tmp_sgpr=alloc_tmp_sgpr,
        )
        context.s_setprio(0)
        context.s_nop(0 if num_c_blks >= 2 else 6)

        if cfg.ping_pong:
            # B2 for Group A / B3 for Group B
            context.s_barrier()
        elif cfg.use_separate_lds:
            context.comment("Transpose V into separate LDS_V and prefetch next K")
            emit_lds_write_v_transposed(do_barrier=False)
            context.s_add_i32(Sgpr(s_kv_next), Sgpr(s_kv_start), cfg.block_c)
            context.s_cmp_lt_u32(Sgpr(s_kv_next), Sgpr(s_kv_limit))
            context.s_cbranch_scc0(lbl("skip_next_k"))
            context.comment("Prefetch next K block from global memory")
            emit_global_load_kv(s_srd_k, s_kv_next)
            context.label(lbl("skip_next_k"))

        # Online Softmax (per Q tile)
        context.comment("Online Softmax (2x ds_bpermute_b32, 0 LDS)")
        for qt in range(q_tiles):
            qlbl = lambda s, _qt=qt: lbl(f"{s}_q{_qt}")
            for c_blk in range(num_c_blks):
                for r in range(4):
                    v_s = Vgpr(v_s_vals[c_blk] + r)
                    context.v_accvgpr_read_b32(v_s, AccVgpr(a_s_acc_list[qt][c_blk] + r))
                    context.v_mul_f32(v_s, v_s, Sgpr(s_scale_log2e))

            context.s_cmp_eq_u32(Sgpr(s_softcap_log2e), 0)
            context.s_cbranch_scc1(qlbl("skip_softcap"))
            for c_blk in range(num_c_blks):
                for r in range(4):
                    v_s = Vgpr(v_s_vals[c_blk] + r)
                    context.v_mul_f32(v_s, Sgpr(s_two_over_cap), v_s)
                    context.v_exp_f32(v_s, v_s)
                    context.s_nop(0)
                    context.v_add_f32(v_s, 1.0, v_s)
                    context.v_rcp_f32(v_s, v_s)
                    context.s_nop(0)
                    context.v_fma_f32(v_s, -2.0, v_s, 1.0)
                    context.v_mul_f32(v_s, Sgpr(s_softcap_log2e), v_s)
            context.label(qlbl("skip_softcap"))

            with alloc_tmp_vgpr(5) as vtmp_pool:
                v_k_glob, v_m_blk, v_m_new, v_alpha, v_neg_inf = vtmp_pool.split(1)
                context.v_mov_b32(v_neg_inf, Sgpr(s_neg_inf))

                # Fast scalar interior-tile mask skip:
                # Skip all masks if kv_end <= seq_kv AND (causal == 0 OR kv_end <= q_abs_start)
                # AND (window_size == 0 OR kv_start + window_size >= q_abs_end)
                with alloc_tmp_sgpr(2) as stmp_mask:
                    s_kv_end, s_win_end = stmp_mask.split(1)
                    context.s_add_i32(s_kv_end, Sgpr(s_kv_start), cfg.block_c)
                    context.s_cmp_le_u32(s_kv_end, Sgpr(s_seq_kv))
                    context.s_cbranch_scc0(qlbl("do_masks"))
                    context.s_cmp_eq_u32(Sgpr(s_causal), 0)
                    context.s_cbranch_scc1(qlbl("check_win_skip"))
                    context.s_cmp_le_u32(s_kv_end, Sgpr(s_q_abs_start))
                    context.s_cbranch_scc0(qlbl("do_masks"))
                    context.label(qlbl("check_win_skip"))
                    context.s_cmp_eq_u32(Sgpr(s_window_size), 0)
                    context.s_cbranch_scc1(qlbl("skip_masks"))
                    context.s_add_i32(s_win_end, Sgpr(s_kv_start), Sgpr(s_window_size))
                    context.s_cmp_ge_u32(s_win_end, Sgpr(s_q_abs_end))
                    context.s_cbranch_scc1(qlbl("skip_masks"))

                context.label(qlbl("do_masks"))
                v_q_abs = v_m_new
                context.v_add_u32(v_q_abs, Vgpr(v_q_global_list[qt]), Sgpr(s_causal_offset))
                # Apply seq_kv, causal, and sliding-window masks
                for c_blk in range(num_c_blks):
                    for r in range(4):
                        v_s = Vgpr(v_s_vals[c_blk] + r)
                        c_off = c_blk * 16 + r
                        if c_off <= 64:
                            context.v_add_u32(v_k_glob, Vgpr(v_k_grp), c_off)
                        else:
                            with alloc_tmp_sgpr(1) as s_coff:
                                context.s_mov_b32(s_coff, c_off)
                                context.v_add_u32(v_k_glob, Vgpr(v_k_grp), s_coff)
                        context.v_add_u32(v_k_glob, v_k_glob, Sgpr(s_kv_start))
                        context.v_cmp_gt_u32(Sgpr(s_seq_kv), v_k_glob)
                        context.v_cndmask_b32(v_s, v_neg_inf, v_s)

                        context.s_cmp_eq_u32(Sgpr(s_causal), 1)
                        context.s_cbranch_scc0(qlbl(f"no_cmask_{c_blk}_{r}"))
                        context.v_cmp_gt_u32(v_k_glob, v_q_abs)
                        context.v_cndmask_b32(v_s, v_s, v_neg_inf)
                        context.label(qlbl(f"no_cmask_{c_blk}_{r}"))

                        context.s_cmp_eq_u32(Sgpr(s_window_size), 0)
                        context.s_cbranch_scc1(qlbl(f"no_wmask_{c_blk}_{r}"))
                        context.v_add_u32(v_k_glob, v_k_glob, Sgpr(s_window_size))
                        context.v_cmp_gt_u32(v_k_glob, v_q_abs)
                        context.v_cndmask_b32(v_s, v_neg_inf, v_s)
                        context.label(qlbl(f"no_wmask_{c_blk}_{r}"))
                context.label(qlbl("skip_masks"))

                # Row max over local elements
                context.v_mov_b32(v_m_blk, Vgpr(v_s_vals[0]))
                for c_blk in range(num_c_blks):
                    for r in range(4):
                        if c_blk == 0 and r == 0:
                            continue
                        context.v_max_f32(v_m_blk, v_m_blk, Vgpr(v_s_vals[c_blk] + r))

                # Cross-lane max reduction (lane ^ 16, lane ^ 32)
                v_tmp_perm = v_k_glob
                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm16), v_m_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_max_f32(v_m_blk, v_m_blk, v_tmp_perm)
                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm32), v_m_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_max_f32(v_m_blk, v_m_blk, v_tmp_perm)

                context.v_max_f32(v_m_new, Vgpr(v_m_list[qt]), v_m_blk)
                context.v_cmp_gt_f32(v_m_blk, Vgpr(v_m_list[qt]))
                context.s_cbranch_vccz(qlbl("skip_o_rescale"))

                # v_alpha = exp2(v_m - v_m_new)
                context.v_sub_f32(v_alpha, Vgpr(v_m_list[qt]), v_m_new)
                context.v_exp_f32(v_alpha, v_alpha)
                context.s_nop(0)

                # Rescale v_l and O_acc (skip O_acc rescale on first tile kv_start == 0)
                context.v_mul_f32(Vgpr(v_l_list[qt]), Vgpr(v_l_list[qt]), v_alpha)
                context.s_cmp_eq_u32(Sgpr(s_kv_start), 0)
                context.s_cbranch_scc1(qlbl("skip_o_rescale"))
                with alloc_tmp_vgpr(2) as v_o_extra:
                    v_o0 = v_k_glob
                    v_o1 = v_neg_inf
                    v_o2, v_o3 = v_o_extra.split(1)
                    o_tmps = (v_o0, v_o1, v_o2, v_o3)
                    for d_blk in range(num_d_blks):
                        for r in range(4):
                            context.v_accvgpr_read_b32(o_tmps[r], AccVgpr(a_o_acc_list[qt][d_blk] + r))
                        for r in range(4):
                            context.v_mul_f32(o_tmps[r], o_tmps[r], v_alpha)
                        for r in range(4):
                            context.v_accvgpr_write_b32(AccVgpr(a_o_acc_list[qt][d_blk] + r), o_tmps[r])
                context.label(qlbl("skip_o_rescale"))

                # Compute P = exp2(S - v_m_new) (4-wide interleaved to avoid VALUTransUseHazard)
                for c_blk in range(num_c_blks):
                    for r in range(4):
                        v_s = Vgpr(v_s_vals[c_blk] + r)
                        context.v_sub_f32(v_s, v_s, v_m_new)
                    for r in range(4):
                        v_s = Vgpr(v_s_vals[c_blk] + r)
                        context.v_exp_f32(v_s, v_s)
                    context.s_nop(0)

                # Sum P into v_l_blk and reduce across lane^16, lane^32
                v_l_blk = v_alpha
                context.v_mov_b32(v_l_blk, Vgpr(v_s_vals[0]))
                for c_blk in range(num_c_blks):
                    for r in range(4):
                        if c_blk == 0 and r == 0:
                            continue
                        context.v_add_f32(v_l_blk, v_l_blk, Vgpr(v_s_vals[c_blk] + r))

                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm16), v_l_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_add_f32(v_l_blk, v_l_blk, v_tmp_perm)
                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm32), v_l_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_add_f32(v_l_blk, v_l_blk, v_tmp_perm)

                context.v_add_f32(Vgpr(v_l_list[qt]), Vgpr(v_l_list[qt]), v_l_blk)
                context.v_mov_b32(Vgpr(v_m_list[qt]), v_m_new)

            # Pack P^T into v_p_pack_list[qt][c_blk][0:1] (FP16 or BF16)
            if cfg.dtype == DataType.FP16:
                for c_blk in range(num_c_blks):
                    context.v_cvt_pkrtz_f16_f32(
                        Vgpr(v_p_pack_list[qt][c_blk]), Vgpr(v_s_vals[c_blk]), Vgpr(v_s_vals[c_blk] + 1)
                    )
                    context.v_cvt_pkrtz_f16_f32(
                        Vgpr(v_p_pack_list[qt][c_blk] + 1), Vgpr(v_s_vals[c_blk] + 2), Vgpr(v_s_vals[c_blk] + 3)
                    )
            else:
                # Fast BF16 round-to-nearest pack in inner loop: add 0x7FFF bias, then permute upper 16 bits
                with alloc_tmp_sgpr(2) as stmp_bf16:
                    s_perm_bf16, s_bf16_bias = stmp_bf16.split(1)
                    context.s_mov_b32(s_perm_bf16, 0x07060302)
                    context.s_mov_b32(s_bf16_bias, 0x7FFF)
                    for c_blk in range(num_c_blks):
                        for pair_idx in range(2):
                            v0 = Vgpr(v_s_vals[c_blk] + pair_idx * 2)
                            v1 = Vgpr(v_s_vals[c_blk] + pair_idx * 2 + 1)
                            context.v_add_u32(v0, v0, s_bf16_bias)
                            context.v_add_u32(v1, v1, s_bf16_bias)
                            context.v_perm_b32(
                                Vgpr(v_p_pack_list[qt][c_blk] + pair_idx), v1, v0, s_perm_bf16
                            )

        if cfg.ping_pong:
            context.s_add_i32(Sgpr(s_kv_next), Sgpr(s_kv_start), cfg.block_c)
            context.s_cmp_lt_u32(Sgpr(s_wid), 4)
            context.s_cbranch_scc0(lbl("pp_b_after_sm"))
            context.s_barrier()  # B3 for Group A
            emit_lds_write_v_transposed(do_barrier=False)
            context.s_cmp_lt_u32(Sgpr(s_kv_next), Sgpr(s_kv_limit))
            context.s_cbranch_scc0(lbl("skip_next_k"))
            emit_global_load_kv(s_srd_k, s_kv_next)
            context.label(lbl("skip_next_k"))
            context.label(lbl("pp_b_after_sm"))
            context.s_barrier()  # B4 for all 8 waves
        elif cfg.use_separate_lds:
            context.s_barrier()
        else:
            # Barrier before overwriting LDS with V_T, then transpose & drain V -> LDS
            context.s_barrier()
            context.comment("Transpose V in-register (v_perm_b32) and write V_T into LDS")
            emit_lds_write_v_transposed()

            # Prefetch next K block from global memory to overlap with MFMA2
            context.s_add_i32(Sgpr(s_kv_next), Sgpr(s_kv_start), cfg.block_c)
            context.s_cmp_lt_u32(Sgpr(s_kv_next), Sgpr(s_kv_limit))
            context.s_cbranch_scc0(lbl("skip_next_k"))
            context.comment("Prefetch next K block from global memory")
            emit_global_load_kv(s_srd_k, s_kv_next)
            context.label(lbl("skip_next_k"))

        # MFMA2: O^T += V^T @ P^T (4-deep LDS prefetch ring buffer)
        context.comment("MFMA2: O^T += V^T @ P^T (4-deep LDS ring)")
        mfma2_steps = [
            (c_blk, d_blk)
            for c_blk in range(num_c_blks)
            for d_blk in range(num_d_blks)
        ]
        context.s_setprio(1)
        _emit_lds_ring_mfma_multi_q(
            context,
            alloc_tmp_vgpr,
            mfma_fn,
            mfma2_steps,
            v_lds_v_base,
            a_o_acc_list,
            v_p_pack_list,
            (lambda c_blk, d_blk: d_blk * 16 * cfg.vt_lds_stride_bytes)
            if cfg.use_xor_swizzle
            else (lambda c_blk, d_blk: d_blk * 16 * cfg.vt_lds_stride_bytes + c_blk * 16 * 2),
            ring_vgpr_base=v_s_vals[0] if num_c_blks >= 2 else None,
            lds_xor_fn=(lambda c_blk, d_blk: c_blk * 32) if cfg.use_xor_swizzle else None,
            alloc_tmp_sgpr=alloc_tmp_sgpr,
        )
        context.s_setprio(0)

        if not cfg.use_separate_lds:
            context.s_barrier()
        context.s_mov_b32(Sgpr(s_kv_start), Sgpr(s_kv_next))
        context.s_cmp_lt_u32(Sgpr(s_kv_start), Sgpr(s_kv_limit))
        context.s_cbranch_scc1(lbl("kv_loop"))
        context.label(lbl("kv_loop_end"))

        # 7. Final normalize O_acc *= 1 / v_l and store O
        context.comment("Normalize O and store to global memory")
        # v_s_vals is dead after kv_loop_end; reuse its VGPRs so epilogue stays <= 80 VGPRs
        context.vgpr_counter = v_s_vals[0]
        if context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        with alloc_tmp_vgpr(7) as vtmp_pool:
            v_o0, v_o1, v_o2, v_o3, v_inv_l, v_off, v_oob = vtmp_pool.split(1)
            context.v_mov_b32(v_oob, 0x7FFFFFFF)
            for qt in range(q_tiles):
                context.v_rcp_f32(v_inv_l, Vgpr(v_l_list[qt]))
                context.s_nop(0)
                # If v_l == 0.0 (e.g. causal empty row), set v_inv_l = 0.0
                context.v_mov_b32(v_off, 0)
                context.v_cmp_gt_u32(Vgpr(v_l_list[qt]), v_off)
                context.v_cndmask_b32(v_inv_l, 0, v_inv_l)

                for d_blk in range(num_d_blks):
                    for idx, vr in enumerate((v_o0, v_o1, v_o2, v_o3)):
                        context.v_accvgpr_read_b32(vr, AccVgpr(a_o_acc_list[qt][d_blk] + idx))
                        context.v_mul_f32(vr, vr, v_inv_l)

                    v_out0 = Vgpr(v_q_reg_list[qt][d_blk])
                    v_out1 = Vgpr(v_q_reg_list[qt][d_blk] + 1)
                    if cfg.dtype == DataType.FP16:
                        context.v_cvt_pkrtz_f16_f32(v_out0, v_o0, v_o1)
                        context.v_cvt_pkrtz_f16_f32(v_out1, v_o2, v_o3)
                    else:
                        with alloc_tmp_sgpr(1) as s_perm_bf16:
                            with alloc_tmp_vgpr(2) as v_bf_tmp:
                                v_lsb, v_bias = v_bf_tmp.split(1)
                                context.s_mov_b32(s_perm_bf16, 0x07060302)
                                for vr in (v_o0, v_o1, v_o2, v_o3):
                                    context.v_lshrrev_b32(v_lsb, 16, vr)
                                    context.v_and_b32(v_lsb, 1, v_lsb)
                                    context.v_add_u32(v_bias, 0x7FFF, v_lsb)
                                    context.v_add_u32(vr, vr, v_bias)
                                context.v_perm_b32(v_out0, v_o1, v_o0, s_perm_bf16)
                                context.v_perm_b32(v_out1, v_o3, v_o2, s_perm_bf16)

                    context.v_mul_lo_u32(v_off, Vgpr(v_q_global_list[qt]), Sgpr(s_head_dim))
                    context.v_add_u32(v_off, v_off, Vgpr(v_k_grp))
                    if d_blk > 0:
                        d_off = d_blk * 16
                        if d_off <= 64:
                            context.v_add_u32(v_off, v_off, d_off)
                        else:
                            with alloc_tmp_sgpr(1) as s_d_off:
                                context.s_mov_b32(s_d_off, d_off)
                                context.v_add_u32(v_off, v_off, s_d_off)
                    context.v_lshlrev_b32(v_off, 1, v_off)
                    context.v_cmp_gt_u32(Sgpr(s_seq_q), Vgpr(v_q_global_list[qt]))
                    context.v_cndmask_b32(v_off, v_oob, v_off)
                    context.buffer_store_dwordx2(
                        VgprRange(v_q_reg_list[qt][d_blk], 2),
                        v_off,
                        SgprRange(s_srd_o, 4),
                        0,
                        0,
                    )

        context.s_waitcnt(vmcnt=0)
        context.s_endpgm()
        return context.materialize()

    def implementation_fp8(cfg: FlashAttentionConfig):
        lbl = lambda s: f".L_{name}_{s}"
        q_tiles = cfg.q_tiles_per_wave
        num_d_blks_q = cfg.head_dim // 32
        num_c_blks = cfg.block_c // 16
        num_c_pairs = cfg.block_c // 32
        num_d_blks_o = cfg.head_dim // 16
        mfma_fn = context.v_mfma_f32_16x16x32_fp8_fp8

        # Reserve system SGPRs: s[0:1]=kernarg, s[2]=wg_id_x (h_q), s[3]=wg_id_y (b), s[4]=wg_id_z (q_blk)
        s_kv_start = 5
        s_q_block_end = 6
        s_h_kv = 7
        s_q_block_start = 8
        s_kv_limit = 9
        s_kv_next = 10
        s_kernargs = 12  # 4-aligned for s_load_dwordx4
        context.sgpr_counter = s_kernargs + 18  # 72 bytes = 18 dwords

        s_seq_q = s_kernargs + 8
        s_seq_kv = s_kernargs + 9
        s_num_hq = s_kernargs + 10
        s_num_hkv = s_kernargs + 11
        s_scale_log2e = s_kernargs + 12
        s_causal = s_kernargs + 13
        s_window_size = s_kernargs + 14
        s_causal_offset = s_kernargs + 15
        s_softcap_log2e = s_kernargs + 16
        s_two_over_cap = s_kernargs + 17

        s_srd_q = ((context.sgpr_counter + 3) // 4) * 4
        context.sgpr_counter = s_srd_q + 4
        s_srd_k = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_v = context.sgpr_counter; context.sgpr_counter += 4
        s_srd_o = context.sgpr_counter; context.sgpr_counter += 4
        s_neg_inf = context.sgpr_counter; context.sgpr_counter += 1
        s_lds_stride = context.sgpr_counter; context.sgpr_counter += 1
        s_head_dim = context.sgpr_counter; context.sgpr_counter += 1
        s_seven = context.sgpr_counter; context.sgpr_counter += 1
        s_wid = context.sgpr_counter; context.sgpr_counter += 1
        s_q_abs_start = context.sgpr_counter; context.sgpr_counter += 1
        s_q_abs_end = context.sgpr_counter; context.sgpr_counter += 1
        context.max_sgpr = max(context.max_sgpr, context.sgpr_counter)

        # VGPR allocations (v[0] = t_id)
        context.vgpr_counter = 1
        v_tid = 0
        v_wid = context.vgpr_counter; context.vgpr_counter += 1
        v_lane = context.vgpr_counter; context.vgpr_counter += 1
        v_q_local = context.vgpr_counter; context.vgpr_counter += 1
        v_k_grp = context.vgpr_counter; context.vgpr_counter += 1
        v_q_global_list = [context.vgpr_counter + i for i in range(q_tiles)]
        context.vgpr_counter += q_tiles
        v_perm16 = context.vgpr_counter; context.vgpr_counter += 1
        v_perm32 = context.vgpr_counter; context.vgpr_counter += 1
        v_m_list = [context.vgpr_counter + i for i in range(q_tiles)]
        context.vgpr_counter += q_tiles
        v_l_list = [context.vgpr_counter + i for i in range(q_tiles)]
        context.vgpr_counter += q_tiles
        v_lds_k_read = context.vgpr_counter; context.vgpr_counter += 1
        v_lds_v_base = context.vgpr_counter; context.vgpr_counter += 1

        # Compact cooperative KV indexing (4 VGPRs -> v[0..15], naturally even-aligned)
        v_kv_row0 = context.vgpr_counter; context.vgpr_counter += 1
        v_kv_col_elem = context.vgpr_counter; context.vgpr_counter += 1
        v_kv_lds_off = context.vgpr_counter; context.vgpr_counter += 1
        v_vt_lds_off = context.vgpr_counter; context.vgpr_counter += 1

        # Q resident in VGPRs: q_tiles * num_d_blks_q * 2 VGPRs (even-aligned)
        if context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        v_q_reg_list = []
        for _ in range(q_tiles):
            regs = []
            for _ in range(num_d_blks_q):
                base = context.vgpr_counter
                context.vgpr_counter += 2
                regs.append(base)
            v_q_reg_list.append(regs)

        # Packed P^T in VGPRs: q_tiles * num_c_pairs * 2 VGPRs
        v_p_pack_list = []
        for _ in range(q_tiles):
            regs = []
            for _ in range(num_c_pairs):
                base = context.vgpr_counter
                context.vgpr_counter += 2
                regs.append(base)
            v_p_pack_list.append(regs)

        # Cooperative K/V load buffer: chunks_per_thread * 2 VGPRs (even-aligned)
        chunks_per_row = cfg.head_dim // 8
        num_row_quads = cfg.block_c // 4
        eff_workitems = min(cfg.num_workitems, num_row_quads * chunks_per_row)
        active_kv_waves = eff_workitems // 64
        total_kv_chunks = (cfg.block_c * cfg.head_dim) // 8
        chunks_per_thread = total_kv_chunks // eff_workitems
        v_kv_buf = []
        for _ in range(chunks_per_thread):
            v_kv_buf.append(context.vgpr_counter)
            context.vgpr_counter += 2

        # Scratch for softmax S^T values (shared across Q tiles): num_c_blks * 4 VGPRs
        v_s_vals = []
        for _ in range(num_c_blks):
            base = context.vgpr_counter
            context.vgpr_counter += 4
            v_s_vals.append(base)

        # AGPRs: O_acc (q_tiles * num_d_blks_o * 4) + S_acc (q_tiles * num_c_blks * 4)
        a_o_acc_list = []
        for _ in range(q_tiles):
            accs = []
            for _ in range(num_d_blks_o):
                base = context.agpr_counter
                context.agpr_counter += 4
                accs.append(base)
            a_o_acc_list.append(accs)
        a_s_acc_list = []
        for _ in range(q_tiles):
            accs = []
            for _ in range(num_c_blks):
                base = context.agpr_counter
                context.agpr_counter += 4
                accs.append(base)
            a_s_acc_list.append(accs)
        context.max_agpr = max(context.max_agpr, context.agpr_counter)

        # 1. Load kernargs
        context.comment("Load FA2 FP8 kernargs (64 bytes)")
        context.s_mov_b32(Sgpr(s_neg_inf), _float_bits(-1e30))
        context.s_mov_b32(Sgpr(s_lds_stride), cfg.lds_stride_bytes)
        context.s_mov_b32(Sgpr(s_head_dim), cfg.head_dim)
        context.s_mov_b32(Sgpr(s_seven), _float_bits(7.0))
        context.s_load_dwordx4(SgprRange(s_kernargs, 4), SgprRange(0, 2), 0)
        context.s_load_dwordx4(SgprRange(s_kernargs + 4, 4), SgprRange(0, 2), 16)
        context.s_load_dwordx4(SgprRange(s_kernargs + 8, 4), SgprRange(0, 2), 32)
        context.s_load_dwordx4(SgprRange(s_kernargs + 12, 4), SgprRange(0, 2), 48)
        context.s_load_dwordx2(SgprRange(s_kernargs + 16, 2), SgprRange(0, 2), 64)
        context.s_waitcnt(lgkmcnt=0)

        # 2. Setup SRDs: Q/K/V = FP8 (1 byte), O = FP16 (2 bytes)
        context.comment("Setup SRDs for Q/K/V (FP8) and O (FP16)")
        with alloc_tmp_sgpr(4) as stmp_q:
            s_gqa_ratio, s_rem, s_lo, s_hi = stmp_q.split(1)
            context.s_div_u32(s_gqa_ratio, s_rem, Sgpr(s_num_hq), Sgpr(s_num_hkv), label_prefix=lbl("gqa_ratio_"))
            context.s_div_u32(Sgpr(s_h_kv), s_rem, Sgpr(2), s_gqa_ratio, label_prefix=lbl("gqa_hkv_"))

            s_head_idx = s_gqa_ratio
            s_head_bytes = s_rem
            context.s_mul_i32(s_head_idx, Sgpr(3), Sgpr(s_num_hq))
            context.s_add_i32(s_head_idx, s_head_idx, Sgpr(2))

            # Q (FP8: seq_q * head_dim * 1)
            context.s_mul_i32(s_head_bytes, Sgpr(s_seq_q), cfg.head_dim)
            context.s_mul_i32(s_lo, s_head_idx, s_head_bytes)
            context.s_mul_hi_u32(s_hi, s_head_idx, s_head_bytes)
            context.s_add_u32(Sgpr(s_srd_q), Sgpr(s_kernargs), s_lo)
            context.s_addc_u32(Sgpr(s_srd_q + 1), Sgpr(s_kernargs + 1), s_hi)
            context.s_mov_b32(Sgpr(s_srd_q + 2), s_head_bytes)
            context.s_mov_b32(Sgpr(s_srd_q + 3), 0x20000)

            # O (FP16: seq_q * head_dim * 2)
            context.s_mul_i32(s_head_bytes, Sgpr(s_seq_q), cfg.head_dim * 2)
            context.s_mul_i32(s_lo, s_head_idx, s_head_bytes)
            context.s_mul_hi_u32(s_hi, s_head_idx, s_head_bytes)
            context.s_add_u32(Sgpr(s_srd_o), Sgpr(s_kernargs + 6), s_lo)
            context.s_addc_u32(Sgpr(s_srd_o + 1), Sgpr(s_kernargs + 7), s_hi)
            context.s_mov_b32(Sgpr(s_srd_o + 2), s_head_bytes)
            context.s_mov_b32(Sgpr(s_srd_o + 3), 0x20000)

            # K/V (FP8: seq_kv * head_dim * 1)
            context.s_mul_i32(s_head_idx, Sgpr(3), Sgpr(s_num_hkv))
            context.s_add_i32(s_head_idx, s_head_idx, Sgpr(s_h_kv))
            context.s_mul_i32(s_head_bytes, Sgpr(s_seq_kv), cfg.head_dim)
            context.s_mul_i32(s_lo, s_head_idx, s_head_bytes)
            context.s_mul_hi_u32(s_hi, s_head_idx, s_head_bytes)
            for srd_dst, ptr_src in ((s_srd_k, s_kernargs + 2), (s_srd_v, s_kernargs + 4)):
                context.s_add_u32(Sgpr(srd_dst), Sgpr(ptr_src), s_lo)
                context.s_addc_u32(Sgpr(srd_dst + 1), Sgpr(ptr_src + 1), s_hi)
                context.s_mov_b32(Sgpr(srd_dst + 2), s_head_bytes)
                context.s_mov_b32(Sgpr(srd_dst + 3), 0x20000)

        # 3. Wave & lane coordinates
        context.v_lshrrev_b32(Vgpr(v_wid), 6, Vgpr(v_tid))
        context.v_and_b32(Vgpr(v_lane), 63, Vgpr(v_tid))
        context.v_and_b32(Vgpr(v_q_local), 15, Vgpr(v_lane))
        context.v_lshrrev_b32(Vgpr(v_k_grp), 4, Vgpr(v_lane))
        context.v_lshlrev_b32(Vgpr(v_k_grp), 2, Vgpr(v_k_grp))  # 0, 4, 8, 12 (for Softmax & O epilogue)

        # Reverse wg_id_z when causal != 0
        with alloc_tmp_sgpr(2) as stmp_qblk:
            s_q_blk_id, s_num_q_blks = stmp_qblk.split(1)
            context.s_mov_b32(s_q_blk_id, Sgpr(4))
            context.s_cmp_eq_u32(Sgpr(s_causal), 0)
            context.s_cbranch_scc1(lbl("q_blk_linear"))
            log2_br = int(math.log2(cfg.block_r))
            context.s_add_i32(s_num_q_blks, Sgpr(s_seq_q), cfg.block_r - 1)
            context.s_lshr_b32(s_num_q_blks, s_num_q_blks, log2_br)
            context.s_sub_i32(s_num_q_blks, s_num_q_blks, 1)
            context.s_sub_i32(s_q_blk_id, s_num_q_blks, Sgpr(4))
            context.label(lbl("q_blk_linear"))
            context.s_mul_i32(Sgpr(s_q_block_start), s_q_blk_id, cfg.block_r)
        context.s_add_i32(Sgpr(s_q_block_end), Sgpr(s_q_block_start), cfg.block_r)
        context.s_add_i32(Sgpr(s_q_abs_start), Sgpr(s_q_block_start), Sgpr(s_causal_offset))
        context.s_add_i32(Sgpr(s_q_abs_end), Sgpr(s_q_block_end), Sgpr(s_causal_offset))
        q_wave_shift = 4 if q_tiles == 1 else 5
        context.v_lshlrev_b32(Vgpr(v_q_global_list[0]), q_wave_shift, Vgpr(v_wid))
        context.v_add_u32(Vgpr(v_q_global_list[0]), Vgpr(v_q_global_list[0]), Vgpr(v_q_local))
        context.v_add_u32(Vgpr(v_q_global_list[0]), Vgpr(v_q_global_list[0]), Sgpr(s_q_block_start))
        if q_tiles == 2:
            context.v_add_u32(Vgpr(v_q_global_list[1]), Vgpr(v_q_global_list[0]), 16)

        # Permute addresses for 4-way cross-lane reduction
        context.v_xor_b32(Vgpr(v_perm16), Vgpr(v_lane), 16)
        context.v_lshlrev_b32(Vgpr(v_perm16), 2, Vgpr(v_perm16))
        context.v_xor_b32(Vgpr(v_perm32), Vgpr(v_lane), 32)
        context.v_lshlrev_b32(Vgpr(v_perm32), 2, Vgpr(v_perm32))
        context.v_readfirstlane_b32(Sgpr(s_wid), Vgpr(v_wid))
        context.v_readfirstlane_b32(Sgpr(s_wid), Vgpr(v_wid))

        # Precompute LDS read offsets for K (MFMA1) and V_T (MFMA2)
        # k_grp_fp8 = v_k_grp * 2 = (lane // 16) * 8 bytes (0, 8, 16, 24)
        with alloc_tmp_vgpr(1) as v_k_grp_fp8:
            context.v_lshlrev_b32(v_k_grp_fp8, 1, Vgpr(v_k_grp))
            context.v_mul_lo_u32(Vgpr(v_lds_k_read), Vgpr(v_q_local), Sgpr(s_lds_stride))
            context.v_add_u32(Vgpr(v_lds_k_read), Vgpr(v_lds_k_read), v_k_grp_fp8)

            with alloc_tmp_sgpr(1) as s_vt_stride:
                context.s_mov_b32(s_vt_stride, cfg.vt_lds_stride_bytes)
                context.v_mul_lo_u32(Vgpr(v_lds_v_base), Vgpr(v_q_local), s_vt_stride)
                context.v_add_u32(Vgpr(v_lds_v_base), Vgpr(v_lds_v_base), v_k_grp_fp8)
                if cfg.lds_v_offset > 0:
                    context.s_mov_b32(s_vt_stride, cfg.lds_v_offset)
                    context.v_add_u32(Vgpr(v_lds_v_base), Vgpr(v_lds_v_base), s_vt_stride)

        # 4. Load Q into v_q_reg_list[qt][d_blk][0:1] (FP8, 8 bytes/lane per d_blk=32)
        context.comment("Load Q FP8 tile into VGPRs")
        with alloc_tmp_vgpr(3) as vtmp_tri:
            v_off, v_oob, v_k_grp_fp8 = vtmp_tri.split(1)
            context.v_mov_b32(v_oob, 0x7FFFFFFF)
            context.v_lshlrev_b32(v_k_grp_fp8, 1, Vgpr(v_k_grp))
            for qt in range(q_tiles):
                for d_blk in range(num_d_blks_q):
                    context.v_mul_lo_u32(v_off, Vgpr(v_q_global_list[qt]), Sgpr(s_head_dim))
                    context.v_add_u32(v_off, v_off, v_k_grp_fp8)
                    if d_blk > 0:
                        d_off = d_blk * 32
                        if d_off <= 64:
                            context.v_add_u32(v_off, v_off, d_off)
                        else:
                            with alloc_tmp_sgpr(1) as s_d_off:
                                context.s_mov_b32(s_d_off, d_off)
                                context.v_add_u32(v_off, v_off, s_d_off)
                    context.v_cmp_gt_u32(Sgpr(s_seq_q), Vgpr(v_q_global_list[qt]))
                    context.v_cndmask_b32(v_off, v_oob, v_off)
                    context.buffer_load_dwordx2(
                        VgprRange(v_q_reg_list[qt][d_blk], 2),
                        v_off,
                        SgprRange(s_srd_q, 4),
                        0,
                        0,
                    )
        context.s_waitcnt(vmcnt=0)

        # Precompute quad-row cooperative K/V base coordinates (8 FP8 bytes per chunk)
        log2_cpr = int(math.log2(chunks_per_row))
        num_col_groups = eff_workitems // chunks_per_row
        assert num_row_quads % num_col_groups == 0
        quads_per_thread = num_row_quads // num_col_groups
        assert quads_per_thread * 4 == chunks_per_thread

        context.v_lshrrev_b32(Vgpr(v_kv_row0), log2_cpr, Vgpr(v_tid))
        context.v_lshlrev_b32(Vgpr(v_kv_row0), 2, Vgpr(v_kv_row0))  # grp_id * 4
        context.v_and_b32(Vgpr(v_kv_col_elem), chunks_per_row - 1, Vgpr(v_tid))
        context.v_lshlrev_b32(Vgpr(v_kv_col_elem), 3, Vgpr(v_kv_col_elem))  # col_byte (0, 8, 16, ...)

        with alloc_tmp_vgpr(1) as v_tmp:
            context.v_mul_lo_u32(Vgpr(v_kv_lds_off), Vgpr(v_kv_row0), Sgpr(s_lds_stride))
            context.v_add_u32(Vgpr(v_kv_lds_off), Vgpr(v_kv_lds_off), Vgpr(v_kv_col_elem))
            with alloc_tmp_sgpr(1) as s_vt_stride:
                context.s_mov_b32(s_vt_stride, cfg.vt_lds_stride_bytes)
                context.v_mul_lo_u32(Vgpr(v_vt_lds_off), Vgpr(v_kv_col_elem), s_vt_stride)
                if cfg.lds_v_offset > 0:
                    context.s_mov_b32(s_vt_stride, cfg.lds_v_offset)
                    context.v_add_u32(Vgpr(v_vt_lds_off), Vgpr(v_vt_lds_off), s_vt_stride)

        # 5. Initialize O_acc = 0, m = -1e20, l = 0
        for qt in range(q_tiles):
            for base in a_o_acc_list[qt]:
                for r in range(4):
                    context.v_accvgpr_write_b32(AccVgpr(base + r), 0)
            context.v_mov_b32(Vgpr(v_m_list[qt]), _float_bits(-1e20))
            context.v_mov_b32(Vgpr(v_l_list[qt]), 0)

        skip_counter = [0]

        def emit_global_load_kv(srd_base: int, s_kv_pos: int) -> None:
            skip_lbl = None
            if active_kv_waves < cfg.num_waves:
                skip_counter[0] += 1
                skip_lbl = lbl(f"skip_gkv_{skip_counter[0]}")
                context.s_cmp_lt_u32(Sgpr(s_wid), active_kv_waves)
                context.s_cbranch_scc0(skip_lbl)
            with alloc_tmp_vgpr(2) as vtmp_pair, alloc_tmp_sgpr(1) as s_row_bytes:
                v_row, v_goff_cur = vtmp_pair.split(1)
                context.s_mov_b32(s_row_bytes, cfg.head_dim)
                for q in range(quads_per_thread):
                    q_row_base = q * num_col_groups * 4
                    context.v_add_u32(v_row, Vgpr(v_kv_row0), Sgpr(s_kv_pos))
                    if q_row_base > 0:
                        if q_row_base <= 64:
                            context.v_add_u32(v_row, v_row, q_row_base)
                        else:
                            with alloc_tmp_sgpr(1) as s_qb:
                                context.s_mov_b32(s_qb, q_row_base)
                                context.v_add_u32(v_row, v_row, s_qb)
                    context.v_mul_lo_u32(v_goff_cur, v_row, Sgpr(s_head_dim))
                    context.v_add_u32(v_goff_cur, v_goff_cur, Vgpr(v_kv_col_elem))
                    for r in range(4):
                        ch = q * 4 + r
                        if r > 0:
                            context.v_add_u32(v_goff_cur, v_goff_cur, s_row_bytes)
                        context.buffer_load_dwordx2(
                            VgprRange(v_kv_buf[ch], 2),
                            v_goff_cur,
                            SgprRange(srd_base, 4),
                            0,
                            0,
                        )
            if skip_lbl is not None:
                context.label(skip_lbl)

        def emit_lds_write_k() -> None:
            skip_lbl = None
            if active_kv_waves < cfg.num_waves:
                skip_counter[0] += 1
                skip_lbl = lbl(f"skip_ldsk_{skip_counter[0]}")
                context.s_cmp_lt_u32(Sgpr(s_wid), active_kv_waves)
                context.s_cbranch_scc0(skip_lbl)
            context.s_waitcnt(vmcnt=0)
            for q in range(quads_per_thread):
                for r in range(4):
                    ch = q * 4 + r
                    lds_const_off = (q * num_col_groups * 4 + r) * cfg.lds_stride_bytes
                    context.ds_write_b64(
                        Vgpr(v_kv_lds_off), VgprRange(v_kv_buf[ch], 2), lds_const_off
                    )
            context.s_waitcnt(lgkmcnt=0)
            if skip_lbl is not None:
                context.label(skip_lbl)
            context.s_barrier()

        def emit_lds_write_v_transposed(do_barrier: bool = True) -> None:
            skip_lbl = None
            if active_kv_waves < cfg.num_waves:
                skip_counter[0] += 1
                skip_lbl = lbl(f"skip_ldsv_{skip_counter[0]}")
                context.s_cmp_lt_u32(Sgpr(s_wid), active_kv_waves)
                context.s_cbranch_scc0(skip_lbl)
            context.s_waitcnt(vmcnt=0)
            with alloc_tmp_sgpr(4) as stmp_perm:
                s_p_b01, s_p_b23, s_p_w0, s_p_w1 = stmp_perm.split(1)
                context.s_mov_b32(s_p_b01, 0x05010400)
                context.s_mov_b32(s_p_b23, 0x07030602)
                context.s_mov_b32(s_p_w0, 0x05040100)
                context.s_mov_b32(s_p_w1, 0x07060302)
                def emit_vt_body(v_all: list[Vgpr]) -> None:
                    t_pair = v_all[0:4]
                    t_col = v_all[4:8]
                    v_rbase = v_all[8]
                    v_vt_col = v_all[9]
                    v_vt_addr = v_all[10]
                    for q in range(quads_per_thread):
                        if q > 0:
                            context.s_waitcnt(lgkmcnt=0)
                        q_row_off = q * num_col_groups * 4
                        if q_row_off == 0:
                            context.v_mov_b32(v_rbase, Vgpr(v_kv_row0))
                        elif q_row_off <= 64:
                            context.v_add_u32(v_rbase, Vgpr(v_kv_row0), q_row_off)
                        else:
                            with alloc_tmp_sgpr(1) as s_qro:
                                context.s_mov_b32(s_qro, q_row_off)
                                context.v_add_u32(v_rbase, Vgpr(v_kv_row0), s_qro)

                        # Interleaved V_T col offset matching v_mfma_f32_16x16x32_fp8_fp8 k_inner layout:
                        # vt_col_byte = ((r_base >> 4) & 1)*4 + ((r_base >> 2) & 3)*8 + (r_base >> 5)*32
                        context.v_lshrrev_b32(v_vt_col, 4, v_rbase)
                        context.v_and_b32(v_vt_col, 1, v_vt_col)
                        context.v_lshlrev_b32(v_vt_col, 2, v_vt_col)
                        context.v_lshrrev_b32(v_vt_addr, 2, v_rbase)
                        context.v_and_b32(v_vt_addr, 3, v_vt_addr)
                        context.v_lshlrev_b32(v_vt_addr, 3, v_vt_addr)
                        context.v_add_u32(v_vt_col, v_vt_col, v_vt_addr)
                        context.v_lshrrev_b32(v_vt_addr, 5, v_rbase)
                        context.v_lshlrev_b32(v_vt_addr, 5, v_vt_addr)
                        context.v_add_u32(v_vt_col, v_vt_col, v_vt_addr)
                        context.v_add_u32(v_vt_addr, Vgpr(v_vt_lds_off), v_vt_col)

                        r0_lo, r0_hi = Vgpr(v_kv_buf[q * 4]), Vgpr(v_kv_buf[q * 4] + 1)
                        r1_lo, r1_hi = Vgpr(v_kv_buf[q * 4 + 1]), Vgpr(v_kv_buf[q * 4 + 1] + 1)
                        r2_lo, r2_hi = Vgpr(v_kv_buf[q * 4 + 2]), Vgpr(v_kv_buf[q * 4 + 2] + 1)
                        r3_lo, r3_hi = Vgpr(v_kv_buf[q * 4 + 3]), Vgpr(v_kv_buf[q * 4 + 3] + 1)

                        # Lower 4 cols (col 0..3)
                        context.v_perm_b32(t_pair[0], r1_lo, r0_lo, s_p_b01)
                        context.v_perm_b32(t_pair[1], r1_lo, r0_lo, s_p_b23)
                        context.v_perm_b32(t_pair[2], r3_lo, r2_lo, s_p_b01)
                        context.v_perm_b32(t_pair[3], r3_lo, r2_lo, s_p_b23)
                        context.v_perm_b32(t_col[0], t_pair[2], t_pair[0], s_p_w0)
                        context.v_perm_b32(t_col[1], t_pair[2], t_pair[0], s_p_w1)
                        context.v_perm_b32(t_col[2], t_pair[3], t_pair[1], s_p_w0)
                        context.v_perm_b32(t_col[3], t_pair[3], t_pair[1], s_p_w1)
                        for c in range(4):
                            context.ds_write_b32(v_vt_addr, t_col[c], c * cfg.vt_lds_stride_bytes)

                        # Upper 4 cols (col 4..7)
                        context.v_perm_b32(t_pair[0], r1_hi, r0_hi, s_p_b01)
                        context.v_perm_b32(t_pair[1], r1_hi, r0_hi, s_p_b23)
                        context.v_perm_b32(t_pair[2], r3_hi, r2_hi, s_p_b01)
                        context.v_perm_b32(t_pair[3], r3_hi, r2_hi, s_p_b23)
                        context.v_perm_b32(t_col[0], t_pair[2], t_pair[0], s_p_w0)
                        context.v_perm_b32(t_col[1], t_pair[2], t_pair[0], s_p_w1)
                        context.v_perm_b32(t_col[2], t_pair[3], t_pair[1], s_p_w0)
                        context.v_perm_b32(t_col[3], t_pair[3], t_pair[1], s_p_w1)
                        for c in range(4):
                            context.ds_write_b32(v_vt_addr, t_col[c], (4 + c) * cfg.vt_lds_stride_bytes)

                if num_c_blks * 4 >= 11:
                    emit_vt_body([Vgpr(v_s_vals[0] + i) for i in range(11)])
                else:
                    with alloc_tmp_vgpr(11) as vtmp_pool:
                        emit_vt_body(vtmp_pool.split(1))
            context.s_waitcnt(lgkmcnt=0)
            if skip_lbl is not None:
                context.label(skip_lbl)
            if do_barrier:
                context.s_barrier()

        # 6. KV Block Loop
        context.s_mov_b32(Sgpr(s_kv_limit), Sgpr(s_seq_kv))
        context.s_cmp_eq_u32(Sgpr(s_causal), 0)
        context.s_cbranch_scc1(lbl("kv_limit_ready"))
        context.s_cmp_lt_u32(Sgpr(s_seq_kv), Sgpr(s_q_abs_end))
        context.s_cselect_b32(Sgpr(s_kv_limit), Sgpr(s_seq_kv), Sgpr(s_q_abs_end))
        context.label(lbl("kv_limit_ready"))

        context.s_mov_b32(Sgpr(s_kv_start), 0)
        context.s_cmp_eq_u32(Sgpr(s_window_size), 0)
        context.s_cbranch_scc1(lbl("kv_start_ready"))
        context.s_cmp_ge_u32(Sgpr(s_q_abs_start), Sgpr(s_window_size))
        context.s_cbranch_scc0(lbl("kv_start_ready"))
        context.s_sub_i32(Sgpr(s_kv_start), Sgpr(s_q_abs_start), Sgpr(s_window_size))
        context.s_add_i32(Sgpr(s_kv_start), Sgpr(s_kv_start), 1)
        log2_bc = int(math.log2(cfg.block_c))
        context.s_lshr_b32(Sgpr(s_kv_start), Sgpr(s_kv_start), log2_bc)
        context.s_lshl_b32(Sgpr(s_kv_start), Sgpr(s_kv_start), log2_bc)
        context.label(lbl("kv_start_ready"))
        context.s_cmp_lt_u32(Sgpr(s_kv_start), Sgpr(s_kv_limit))
        context.s_cbranch_scc0(lbl("kv_loop_end"))

        emit_global_load_kv(s_srd_k, s_kv_start)
        context.label(lbl("kv_loop"))

        emit_lds_write_k()
        emit_global_load_kv(s_srd_v, s_kv_start)

        if cfg.ping_pong:
            context.s_cmp_lt_u32(Sgpr(s_wid), 4)
            context.s_cbranch_scc1(lbl("pp_a_mfma1"))
            context.s_barrier()
            context.label(lbl("pp_a_mfma1"))

        # MFMA1: S^T = K @ Q^T (FP8 16x16x32, 4-deep LDS ring)
        context.comment("MFMA1 FP8: S^T = K @ Q^T (4-deep LDS ring)")
        for qt in range(q_tiles):
            for c_blk in range(num_c_blks):
                for r in range(4):
                    context.v_accvgpr_write_b32(AccVgpr(a_s_acc_list[qt][c_blk] + r), 0)
        mfma1_steps = [
            (d_blk, c_blk)
            for d_blk in range(num_d_blks_q)
            for c_blk in range(num_c_blks)
        ]
        context.s_setprio(1)
        _emit_lds_ring_mfma_multi_q(
            context,
            alloc_tmp_vgpr,
            mfma_fn,
            mfma1_steps,
            v_lds_k_read,
            a_s_acc_list,
            v_q_reg_list,
            lambda d_blk, c_blk: c_blk * 16 * cfg.lds_stride_bytes + d_blk * 32,
            ring_vgpr_base=v_s_vals[0] if num_c_blks >= 2 else None,
        )
        context.s_setprio(0)
        context.s_nop(0 if num_c_blks >= 2 else 6)

        if cfg.ping_pong:
            context.s_barrier()
        elif cfg.use_separate_lds:
            context.comment("Transpose V into separate LDS_V and prefetch next K")
            emit_lds_write_v_transposed(do_barrier=False)
            context.s_add_i32(Sgpr(s_kv_next), Sgpr(s_kv_start), cfg.block_c)
            context.s_cmp_lt_u32(Sgpr(s_kv_next), Sgpr(s_kv_limit))
            context.s_cbranch_scc0(lbl("skip_next_k"))
            emit_global_load_kv(s_srd_k, s_kv_next)
            context.label(lbl("skip_next_k"))

        # Online Softmax + P_SCALE=128.0 (+7.0 shift)
        context.comment("Online Softmax + P_SCALE=128.0 FP8 pack")
        for qt in range(q_tiles):
            qlbl = lambda s, _qt=qt: lbl(f"{s}_q{_qt}")
            for c_blk in range(num_c_blks):
                for r in range(4):
                    v_s = Vgpr(v_s_vals[c_blk] + r)
                    context.v_accvgpr_read_b32(v_s, AccVgpr(a_s_acc_list[qt][c_blk] + r))
                    context.v_mul_f32(v_s, v_s, Sgpr(s_scale_log2e))

            context.s_cmp_eq_u32(Sgpr(s_softcap_log2e), 0)
            context.s_cbranch_scc1(qlbl("skip_softcap"))
            for c_blk in range(num_c_blks):
                for r in range(4):
                    v_s = Vgpr(v_s_vals[c_blk] + r)
                    context.v_mul_f32(v_s, Sgpr(s_two_over_cap), v_s)
                    context.v_exp_f32(v_s, v_s)
                    context.s_nop(0)
                    context.v_add_f32(v_s, 1.0, v_s)
                    context.v_rcp_f32(v_s, v_s)
                    context.s_nop(0)
                    context.v_fma_f32(v_s, -2.0, v_s, 1.0)
                    context.v_mul_f32(v_s, Sgpr(s_softcap_log2e), v_s)
            context.label(qlbl("skip_softcap"))

            with alloc_tmp_vgpr(4) as vtmp_pool:
                v_tmp0, v_tmp1, v_m_new, v_alpha = vtmp_pool.split(1)
                v_k_glob = v_tmp0
                v_neg_inf = v_tmp1
                context.v_mov_b32(v_neg_inf, Sgpr(s_neg_inf))

                with alloc_tmp_sgpr(2) as stmp_mask:
                    s_kv_end, s_win_end = stmp_mask.split(1)
                    context.s_add_i32(s_kv_end, Sgpr(s_kv_start), cfg.block_c)
                    context.s_cmp_le_u32(s_kv_end, Sgpr(s_seq_kv))
                    context.s_cbranch_scc0(qlbl("do_masks"))
                    context.s_cmp_eq_u32(Sgpr(s_causal), 0)
                    context.s_cbranch_scc1(qlbl("check_win_skip"))
                    context.s_cmp_le_u32(s_kv_end, Sgpr(s_q_abs_start))
                    context.s_cbranch_scc0(qlbl("do_masks"))
                    context.label(qlbl("check_win_skip"))
                    context.s_cmp_eq_u32(Sgpr(s_window_size), 0)
                    context.s_cbranch_scc1(qlbl("skip_masks"))
                    context.s_add_i32(s_win_end, Sgpr(s_kv_start), Sgpr(s_window_size))
                    context.s_cmp_ge_u32(s_win_end, Sgpr(s_q_abs_end))
                    context.s_cbranch_scc1(qlbl("skip_masks"))

                context.label(qlbl("do_masks"))
                v_q_abs = v_m_new
                context.v_add_u32(v_q_abs, Vgpr(v_q_global_list[qt]), Sgpr(s_causal_offset))
                for c_blk in range(num_c_blks):
                    for r in range(4):
                        v_s = Vgpr(v_s_vals[c_blk] + r)
                        c_off = c_blk * 16 + r
                        if c_off <= 64:
                            context.v_add_u32(v_k_glob, Vgpr(v_k_grp), c_off)
                        else:
                            with alloc_tmp_sgpr(1) as s_coff:
                                context.s_mov_b32(s_coff, c_off)
                                context.v_add_u32(v_k_glob, Vgpr(v_k_grp), s_coff)
                        context.v_add_u32(v_k_glob, v_k_glob, Sgpr(s_kv_start))
                        context.v_cmp_gt_u32(Sgpr(s_seq_kv), v_k_glob)
                        context.v_cndmask_b32(v_s, v_neg_inf, v_s)

                        context.s_cmp_eq_u32(Sgpr(s_causal), 1)
                        context.s_cbranch_scc0(qlbl(f"no_cmask_{c_blk}_{r}"))
                        context.v_cmp_gt_u32(v_k_glob, v_q_abs)
                        context.v_cndmask_b32(v_s, v_s, v_neg_inf)
                        context.label(qlbl(f"no_cmask_{c_blk}_{r}"))

                        context.s_cmp_eq_u32(Sgpr(s_window_size), 0)
                        context.s_cbranch_scc1(qlbl(f"no_wmask_{c_blk}_{r}"))
                        context.v_add_u32(v_k_glob, v_k_glob, Sgpr(s_window_size))
                        context.v_cmp_gt_u32(v_k_glob, v_q_abs)
                        context.v_cndmask_b32(v_s, v_neg_inf, v_s)
                        context.label(qlbl(f"no_wmask_{c_blk}_{r}"))
                context.label(qlbl("skip_masks"))

                v_m_blk = v_tmp0
                v_tmp_perm = v_tmp1
                context.v_mov_b32(v_m_blk, Vgpr(v_s_vals[0]))
                for c_blk in range(num_c_blks):
                    for r in range(4):
                        if c_blk == 0 and r == 0:
                            continue
                        context.v_max_f32(v_m_blk, v_m_blk, Vgpr(v_s_vals[c_blk] + r))

                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm16), v_m_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_max_f32(v_m_blk, v_m_blk, v_tmp_perm)
                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm32), v_m_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_max_f32(v_m_blk, v_m_blk, v_tmp_perm)

                context.v_max_f32(v_m_new, Vgpr(v_m_list[qt]), v_m_blk)
                context.v_cmp_gt_f32(v_m_blk, Vgpr(v_m_list[qt]))
                context.s_cbranch_vccz(qlbl("skip_o_rescale"))

                context.v_sub_f32(v_alpha, Vgpr(v_m_list[qt]), v_m_new)
                context.v_exp_f32(v_alpha, v_alpha)
                context.s_nop(0)

                context.v_mul_f32(Vgpr(v_l_list[qt]), Vgpr(v_l_list[qt]), v_alpha)
                context.s_cmp_eq_u32(Sgpr(s_kv_start), 0)
                context.s_cbranch_scc1(qlbl("skip_o_rescale"))
                for d_blk in range(num_d_blks_o):
                    for pair in range(2):
                        r0, r1 = pair * 2, pair * 2 + 1
                        context.v_accvgpr_read_b32(v_tmp0, AccVgpr(a_o_acc_list[qt][d_blk] + r0))
                        context.v_accvgpr_read_b32(v_tmp1, AccVgpr(a_o_acc_list[qt][d_blk] + r1))
                        context.v_mul_f32(v_tmp0, v_tmp0, v_alpha)
                        context.v_mul_f32(v_tmp1, v_tmp1, v_alpha)
                        context.v_accvgpr_write_b32(AccVgpr(a_o_acc_list[qt][d_blk] + r0), v_tmp0)
                        context.v_accvgpr_write_b32(AccVgpr(a_o_acc_list[qt][d_blk] + r1), v_tmp1)
                context.label(qlbl("skip_o_rescale"))

                context.v_mov_b32(Vgpr(v_m_list[qt]), v_m_new)
                # Shift m_new by -7.0 so exp2(S - (m_new - 7.0)) = 128.0 * P in [0, 128.0]
                context.v_sub_f32(v_m_new, v_m_new, Sgpr(s_seven))

                for c_blk in range(num_c_blks):
                    for r in range(4):
                        v_s = Vgpr(v_s_vals[c_blk] + r)
                        context.v_sub_f32(v_s, v_s, v_m_new)
                    for r in range(4):
                        v_s = Vgpr(v_s_vals[c_blk] + r)
                        context.v_exp_f32(v_s, v_s)
                    context.s_nop(0)

                v_l_blk = v_alpha
                context.v_mov_b32(v_l_blk, Vgpr(v_s_vals[0]))
                for c_blk in range(num_c_blks):
                    for r in range(4):
                        if c_blk == 0 and r == 0:
                            continue
                        context.v_add_f32(v_l_blk, v_l_blk, Vgpr(v_s_vals[c_blk] + r))

                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm16), v_l_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_add_f32(v_l_blk, v_l_blk, v_tmp_perm)
                context.ds_bpermute_b32(v_tmp_perm, Vgpr(v_perm32), v_l_blk)
                context.s_waitcnt(lgkmcnt=0)
                context.v_add_f32(v_l_blk, v_l_blk, v_tmp_perm)

                context.v_add_f32(Vgpr(v_l_list[qt]), Vgpr(v_l_list[qt]), v_l_blk)

            # Pack P_scaled into v_p_pack_list[qt][c_pair][0:1] (FP8 E4M3FNUZ)
            for c_pair in range(num_c_pairs):
                cb0 = c_pair * 2
                cb1 = c_pair * 2 + 1
                context.v_cvt_pk_fp8_f32(
                    Vgpr(v_p_pack_list[qt][c_pair]), Vgpr(v_s_vals[cb0]), Vgpr(v_s_vals[cb0] + 1), word_sel=0
                )
                context.v_cvt_pk_fp8_f32(
                    Vgpr(v_p_pack_list[qt][c_pair]), Vgpr(v_s_vals[cb0] + 2), Vgpr(v_s_vals[cb0] + 3), word_sel=1
                )
                context.v_cvt_pk_fp8_f32(
                    Vgpr(v_p_pack_list[qt][c_pair] + 1), Vgpr(v_s_vals[cb1]), Vgpr(v_s_vals[cb1] + 1), word_sel=0
                )
                context.v_cvt_pk_fp8_f32(
                    Vgpr(v_p_pack_list[qt][c_pair] + 1), Vgpr(v_s_vals[cb1] + 2), Vgpr(v_s_vals[cb1] + 3), word_sel=1
                )

        if cfg.ping_pong:
            context.s_add_i32(Sgpr(s_kv_next), Sgpr(s_kv_start), cfg.block_c)
            context.s_cmp_lt_u32(Sgpr(s_wid), 4)
            context.s_cbranch_scc0(lbl("pp_b_after_sm"))
            context.s_barrier()
            emit_lds_write_v_transposed(do_barrier=False)
            context.s_cmp_lt_u32(Sgpr(s_kv_next), Sgpr(s_kv_limit))
            context.s_cbranch_scc0(lbl("skip_next_k"))
            emit_global_load_kv(s_srd_k, s_kv_next)
            context.label(lbl("skip_next_k"))
            context.label(lbl("pp_b_after_sm"))
            context.s_barrier()
        elif cfg.use_separate_lds:
            context.s_barrier()
        else:
            context.s_barrier()
            emit_lds_write_v_transposed()
            context.s_add_i32(Sgpr(s_kv_next), Sgpr(s_kv_start), cfg.block_c)
            context.s_cmp_lt_u32(Sgpr(s_kv_next), Sgpr(s_kv_limit))
            context.s_cbranch_scc0(lbl("skip_next_k"))
            emit_global_load_kv(s_srd_k, s_kv_next)
            context.label(lbl("skip_next_k"))

        # MFMA2: O^T += V^T @ P^T (FP8 16x16x32, 4-deep LDS ring)
        context.comment("MFMA2 FP8: O^T += V^T @ P^T (4-deep LDS ring)")
        mfma2_steps = [
            (c_pair, d_blk)
            for c_pair in range(num_c_pairs)
            for d_blk in range(num_d_blks_o)
        ]
        context.s_setprio(1)
        _emit_lds_ring_mfma_multi_q(
            context,
            alloc_tmp_vgpr,
            mfma_fn,
            mfma2_steps,
            v_lds_v_base,
            a_o_acc_list,
            v_p_pack_list,
            lambda c_pair, d_blk: d_blk * 16 * cfg.vt_lds_stride_bytes + c_pair * 32,
            ring_vgpr_base=v_s_vals[0] if num_c_blks >= 2 else None,
        )
        context.s_setprio(0)

        if not cfg.use_separate_lds:
            context.s_barrier()

        context.s_mov_b32(Sgpr(s_kv_start), Sgpr(s_kv_next))
        context.s_cmp_lt_u32(Sgpr(s_kv_start), Sgpr(s_kv_limit))
        context.s_cbranch_scc1(lbl("kv_loop"))
        context.label(lbl("kv_loop_end"))

        # 7. Normalize O_acc *= 1 / v_l and store FP16 O
        context.comment("Normalize O and store FP16 to global memory")
        context.vgpr_counter = v_s_vals[0]
        if context.vgpr_counter % 2 != 0:
            context.vgpr_counter += 1
        with alloc_tmp_vgpr(7) as vtmp_pool:
            v_o0, v_o1, v_o2, v_o3, v_inv_l, v_off, v_oob = vtmp_pool.split(1)
            context.v_mov_b32(v_oob, 0x7FFFFFFF)
            for qt in range(q_tiles):
                context.v_rcp_f32(v_inv_l, Vgpr(v_l_list[qt]))
                context.s_nop(0)
                context.v_mov_b32(v_off, 0)
                context.v_cmp_gt_u32(Vgpr(v_l_list[qt]), v_off)
                context.v_cndmask_b32(v_inv_l, 0, v_inv_l)

                for d_blk in range(num_d_blks_o):
                    for idx, vr in enumerate((v_o0, v_o1, v_o2, v_o3)):
                        context.v_accvgpr_read_b32(vr, AccVgpr(a_o_acc_list[qt][d_blk] + idx))
                        context.v_mul_f32(vr, vr, v_inv_l)

                    v_out0 = Vgpr(v_q_reg_list[0][0] + d_blk * 2)
                    v_out1 = Vgpr(v_q_reg_list[0][0] + d_blk * 2 + 1)
                    context.v_cvt_pkrtz_f16_f32(v_out0, v_o0, v_o1)
                    context.v_cvt_pkrtz_f16_f32(v_out1, v_o2, v_o3)

                    context.v_mul_lo_u32(v_off, Vgpr(v_q_global_list[qt]), Sgpr(s_head_dim))
                    context.v_add_u32(v_off, v_off, Vgpr(v_k_grp))
                    if d_blk > 0:
                        d_off = d_blk * 16
                        if d_off <= 64:
                            context.v_add_u32(v_off, v_off, d_off)
                        else:
                            with alloc_tmp_sgpr(1) as s_d_off:
                                context.s_mov_b32(s_d_off, d_off)
                                context.v_add_u32(v_off, v_off, s_d_off)
                    context.v_lshlrev_b32(v_off, 1, v_off)
                    context.v_cmp_gt_u32(Sgpr(s_seq_q), Vgpr(v_q_global_list[qt]))
                    context.v_cndmask_b32(v_off, v_oob, v_off)
                    context.buffer_store_dwordx2(
                        VgprRange(v_out0.index, 2),
                        v_off,
                        SgprRange(s_srd_o, 4),
                        0,
                        0,
                    )

        context.s_waitcnt(vmcnt=0)
        context.s_endpgm()
        return context.materialize()

    def body():
        impl_str = (
            implementation_fp8(config)
            if config.dtype == DataType.FP8
            else implementation(config)
        )
        return f"""
.globl {name}
.p2align 8
.type {name},@function
{name}:
{impl_str}
.L{name}_end:
    .size {name}, .L{name}_end - {name}
"""

    body_str = body()
    meta.sgpr_count = max(context.sgpr_counter, context.max_sgpr)
    meta.vgpr_count = max(context.vgpr_counter, context.max_vgpr)
    meta.agpr_count = max(context.agpr_counter, context.max_agpr)

    context.content.write(header())
    context.content.write(body_str)
    context.content.write(meta.ro_data())
    context.content.write(str(meta))
    return context.content.getvalue()


def generate_fa2_assembly(
    kernel_name: str, config: FlashAttentionConfig
) -> Tuple[str, FunctionMeta]:
    """Generate AMDGCN assembly string and FunctionMeta for FlashAttention-2 Forward."""
    context = GpuContext()
    asm = flash_attention_fwd(
        context, kernel_name, config.arch, config, default_fa2_arguments()
    )
    meta = FunctionMeta(kernel_name, default_fa2_arguments())
    meta.group_segment_fixed_size = config.lds_usage_bytes
    meta.workgroup_size = config.num_workitems
    meta.sgpr_count = max(context.sgpr_counter, context.max_sgpr)
    meta.vgpr_count = max(context.vgpr_counter, context.max_vgpr)
    meta.agpr_count = max(context.agpr_counter, context.max_agpr)
    return asm, meta


def compile_fa2_kernel(
    kernel_name: str, config: FlashAttentionConfig, output_dir: str
) -> int:
    """Assemble and link a FlashAttention-2 Forward kernel into a .co Code Object."""
    os.makedirs(output_dir, exist_ok=True)
    asm, _ = generate_fa2_assembly(kernel_name, config)
    s_path = os.path.join(output_dir, f"{kernel_name}.s")
    o_path = os.path.join(output_dir, f"{kernel_name}.o")
    co_path = os.path.join(output_dir, f"{kernel_name}.co")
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
    return 0
