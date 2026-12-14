from __future__ import annotations
import math

from generator.isa import (
    AccVgprRange,
    Sgpr,
    SgprRange,
    Vgpr,
    VgprRange,
)
from generator.config import DataType, datatype_size
from generator.prologue import KernelState


def min_pipelined_k(config) -> int:
    """Minimum K required to safely execute the pipelined prefetch + mainloop."""
    if config.direct_to_vgpr_a:
        return (3 if config.dtva_pgr2 else 2) * config.depth_k
    if config.single_buffer_lds and config.vmem_stage >= 2:
        return 3 * config.depth_k
    return (config.vmem_stage + 1) * config.depth_k


def _emit_load_and_pack_elem(
    context,
    dst_vgpr: Vgpr,
    v_off: Vgpr,
    v_tmp: Vgpr,
    srd: SgprRange,
    bpe: int,
    sub_idx: int,
) -> None:
    """Load 1 element (4/2/1 bytes) with OOB=0 and pack into dst_vgpr at sub_idx."""
    if bpe == 4:
        context.buffer_load_dword(dst_vgpr, v_off, srd, 0, 0)
        return
    if bpe == 2:
        load_dst = dst_vgpr if sub_idx == 0 else v_tmp
        context.buffer_load_ushort(load_dst, v_off, srd, 0, 0)
        if sub_idx == 0:
            context.s_waitcnt(vmcnt=0)
            context.v_and_b32(dst_vgpr, 0xFFFF, dst_vgpr)
        else:
            context.s_waitcnt(vmcnt=0)
            context.v_lshlrev_b32(v_tmp, sub_idx * 16, v_tmp)
            context.v_or_b32(dst_vgpr, dst_vgpr, v_tmp)
        return
    if bpe == 1:
        load_dst = dst_vgpr if sub_idx == 0 else v_tmp
        context.buffer_load_ubyte(load_dst, v_off, srd, 0, 0)
        if sub_idx == 0:
            context.s_waitcnt(vmcnt=0)
            context.v_and_b32(dst_vgpr, 0xFF, dst_vgpr)
        else:
            context.s_waitcnt(vmcnt=0)
            context.v_lshlrev_b32(v_tmp, sub_idx * 8, v_tmp)
            context.v_or_b32(dst_vgpr, dst_vgpr, v_tmp)
        return
    raise ValueError(f"Unsupported element byte size in tail_k: {bpe}")


def emit_tail_k(state: KernelState) -> None:
    """Emit LDS-free K-residual / small-K loop handling arbitrary K >= 1."""
    context = state.context
    config = state.config
    sgprs = state.sgprs
    vgprs = state.vgprs
    agprs = state.agprs
    lbl = state.lbl

    m_mfma, n_mfma, _, k_mfma = config.mfma
    bpe_a = datatype_size(config.a_type)
    bpe_b = datatype_size(config.b_type)
    k_per_lane_a = k_mfma // (config.wavefront_size // m_mfma)
    k_per_lane_b = k_mfma // (config.wavefront_size // n_mfma)
    num_regs_a = (k_per_lane_a * bpe_a) // 4
    num_regs_b = (k_per_lane_b * bpe_b) // 4
    elems_per_reg_a = 4 // bpe_a
    elems_per_reg_b = 4 // bpe_b
    bpe_log_a = int(math.log2(bpe_a))
    bpe_log_b = int(math.log2(bpe_b))
    log2_m_mfma = int(math.log2(m_mfma))
    log2_n_mfma = int(math.log2(n_mfma))

    # Normal exit from pipelined mainloop + tail_drain:
    # Advance k_idx to K_full = K & ~(depth_k - 1). If K_full == K, skip tail_k_loop.
    context.s_and_b32(
        Sgpr(sgprs.k_idx),
        Sgpr(sgprs.k),
        ~(config.depth_k - 1) & 0xFFFFFFFF,
    )
    context.s_cmp_lt_u32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k))
    context.s_cbranch_scc0(lbl("tail_k_done"))
    context.s_branch(lbl("tail_k_loop_init"))

    # Small-K entry (jumped from _emit_prefetch when K < min_pipelined_k):
    # Wave coordinates (w_id, wt_id, w_col, w_row) are needed by both tail_k_loop and epilogue.
    context.label(lbl("small_k_entry"))
    context.v_lshrrev_b32(Vgpr(vgprs.w_id), 6, Vgpr(vgprs.t_id))
    context.v_and_b32(Vgpr(vgprs.wt_id), config.wavefront_size - 1, Vgpr(vgprs.t_id))
    context.v_lshrrev_b32(
        Vgpr(vgprs.w_col), int(math.log2(config.wave_group[0])), Vgpr(vgprs.w_id)
    )
    context.v_mul_lo_u32(Vgpr(vgprs.w_col), Vgpr(vgprs.w_col), n_mfma)
    context.v_and_b32(Vgpr(vgprs.w_row), config.wave_group[0] - 1, Vgpr(vgprs.w_id))
    context.v_mul_lo_u32(Vgpr(vgprs.w_row), Vgpr(vgprs.w_row), m_mfma)

    context.s_cmp_lt_u32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k))
    context.s_cbranch_scc0(lbl("tail_k_done"))

    # Scratch VGPRs (disjoint from valu_a[0] / valu_b[0] / v_perm_a / w_row / w_col / wt_id)
    v_k_coord = Vgpr(vgprs.t_row)
    v_off = Vgpr(vgprs.t_col)
    v_tmp = Vgpr(vgprs.gl_offset_b[0][0])
    v_oob = Vgpr(vgprs.gl_offset_a[0][0])
    v_coord = Vgpr(vgprs.gl_data_b[0][0][0])
    v_k_stride = Vgpr(
        vgprs.valu_a[1][0][0] if config.direct_to_vgpr_a else vgprs.gl_data_a[0][0][0]
    )

    v_a_base = (
        vgprs.v_perm_a[0][0]
        if (config.direct_to_vgpr_a and not config.trans_a)
        else vgprs.valu_a[0][0][0]
    )
    v_b_base = vgprs.valu_b[0][0][0]

    src_a = VgprRange(v_a_base, num_regs_a) if num_regs_a > 1 else Vgpr(v_a_base)
    src_b = VgprRange(v_b_base, num_regs_b) if num_regs_b > 1 else Vgpr(v_b_base)

    # Materialize 0x7FFFFFFF in a VGPR before the loop (v_cndmask_b32 cannot use a 32-bit literal with vcc)
    context.label(lbl("tail_k_loop_init"))
    context.v_mov_b32(v_oob, 0x7FFFFFFF)
    context.label(lbl("tail_k_loop"))
    context.comment("tail_k_loop: element-wise K-residual MFMA step")

    for j in range(config.wave_tiling[1]):
        if config.vwb > 1:
            col_step = (j // config.vwb) * config.wave_group[1] * n_mfma * config.vwb + (j % config.vwb)
        else:
            col_step = j * config.wave_group[1] * n_mfma

        # Load B operand for tile column j
        for e in range(k_per_lane_b):
            # v_k_coord = k_idx + (wt_id >> log2_n_mfma) * k_per_lane_b + e
            context.v_lshrrev_b32(v_k_coord, log2_n_mfma, Vgpr(vgprs.wt_id))
            if k_per_lane_b > 1:
                context.v_mul_lo_u32(v_k_coord, v_k_coord, k_per_lane_b)
            if e > 0:
                context.v_add_u32(v_k_coord, v_k_coord, e)
            context.v_add_u32(v_k_coord, v_k_coord, Sgpr(sgprs.k_idx))

            # v_off = n_coord = col_idx + w_col + col_step + (wt_id & (n_mfma - 1)) * vwb_stride
            context.v_and_b32(v_off, n_mfma - 1, Vgpr(vgprs.wt_id))
            if config.vwb > 1 and not config.trans_b:
                context.v_mul_lo_u32(v_off, v_off, config.vwb)
            context.v_add_u32(v_off, v_off, Vgpr(vgprs.w_col))
            with state.alloc_tmp_sgpr(1) as stmp:
                context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_step)
                context.v_add_u32(v_off, v_off, stmp)

            context.v_mov_b32(v_coord, v_off)

            # Byte offset into B
            if not config.trans_b:
                context.v_mul_lo_u32(v_off, v_off, Sgpr(sgprs.stride_b_1))
                context.v_add_u32(v_off, v_off, v_k_coord)
            else:
                context.v_mul_lo_u32(v_k_stride, v_k_coord, Sgpr(sgprs.stride_b_1))
                context.v_add_u32(v_off, v_off, v_k_stride)
            if bpe_log_b > 0:
                context.v_lshlrev_b32(v_off, bpe_log_b, v_off)

            # OOB mask when k_coord >= K or n_coord >= N
            context.v_cmp_gt_u32(Sgpr(sgprs.k), v_k_coord)
            context.v_cndmask_b32(v_off, v_oob, v_off)
            context.v_cmp_gt_u32(Sgpr(sgprs.n), v_coord)
            context.v_cndmask_b32(v_off, v_oob, v_off)

            reg_idx = e // elems_per_reg_b
            sub_idx = e % elems_per_reg_b
            _emit_load_and_pack_elem(
                context,
                Vgpr(v_b_base + reg_idx),
                v_off,
                v_tmp,
                SgprRange(sgprs.srd_b, 4),
                bpe_b,
                sub_idx,
            )

        for i in range(config.wave_tiling[0]):
            if config.direct_to_vgpr_a and not config.trans_a:
                row_step = (i // 2) * config.wave_group[0] * (2 * m_mfma) + (i % 2)
            elif config.direct_to_vgpr_a:
                row_step = i * m_mfma
            else:
                row_step = i * config.wave_group[0] * m_mfma
            # Load A operand for tile row i
            for e in range(k_per_lane_a):
                context.v_lshrrev_b32(v_k_coord, log2_m_mfma, Vgpr(vgprs.wt_id))
                if k_per_lane_a > 1:
                    context.v_mul_lo_u32(v_k_coord, v_k_coord, k_per_lane_a)
                if e > 0:
                    context.v_add_u32(v_k_coord, v_k_coord, e)
                context.v_add_u32(v_k_coord, v_k_coord, Sgpr(sgprs.k_idx))

                # v_off = m_coord
                context.v_and_b32(v_off, m_mfma - 1, Vgpr(vgprs.wt_id))
                if config.direct_to_vgpr_a and not config.trans_a:
                    context.v_lshlrev_b32(v_off, 1, v_off)
                    context.v_lshlrev_b32(v_k_stride, 1, Vgpr(vgprs.w_row))
                    context.v_add_u32(v_off, v_off, v_k_stride)
                elif config.direct_to_vgpr_a:
                    context.v_mul_lo_u32(v_k_stride, Vgpr(vgprs.w_row), config.wave_tiling[0])
                    context.v_add_u32(v_off, v_off, v_k_stride)
                else:
                    context.v_add_u32(v_off, v_off, Vgpr(vgprs.w_row))
                with state.alloc_tmp_sgpr(1) as stmp:
                    context.s_add_i32(stmp, Sgpr(sgprs.row_idx), row_step)
                    context.v_add_u32(v_off, v_off, stmp)

                context.v_mov_b32(v_coord, v_off)

                if not config.trans_a:
                    context.v_mul_lo_u32(v_k_stride, v_k_coord, Sgpr(sgprs.stride_a_1))
                    context.v_add_u32(v_off, v_off, v_k_stride)
                else:
                    context.v_mul_lo_u32(v_off, v_off, Sgpr(sgprs.stride_a_1))
                    context.v_add_u32(v_off, v_off, v_k_coord)
                if bpe_log_a > 0:
                    context.v_lshlrev_b32(v_off, bpe_log_a, v_off)

                context.v_cmp_gt_u32(Sgpr(sgprs.k), v_k_coord)
                context.v_cndmask_b32(v_off, v_oob, v_off)
                context.v_cmp_gt_u32(Sgpr(sgprs.m), v_coord)
                context.v_cndmask_b32(v_off, v_oob, v_off)

                reg_idx = e // elems_per_reg_a
                sub_idx = e % elems_per_reg_a
                _emit_load_and_pack_elem(
                    context,
                    Vgpr(v_a_base + reg_idx),
                    v_off,
                    v_tmp,
                    SgprRange(sgprs.srd_a, 4),
                    bpe_a,
                    sub_idx,
                )

            context.s_waitcnt(vmcnt=0)
            context.s_nop(2)
            acc = AccVgprRange(agprs.arpgs[j][i], agprs.num_reg_per_thread)
            context.mfma_inst(config.mfma, config.a_type, config.b_type)(
                acc, src_a, src_b, acc
            )

    context.s_add_i32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k_idx), k_mfma)
    context.s_cmp_lt_u32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k))
    context.s_cbranch_scc1(lbl("tail_k_loop"))

    context.label(lbl("tail_k_done"))
