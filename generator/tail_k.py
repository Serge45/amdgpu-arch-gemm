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


def _emit_load_elem_async(
    context,
    dst_vgpr: Vgpr,
    v_off: Vgpr,
    srd: SgprRange,
    bpe: int,
) -> None:
    """Issue an asynchronous 4/2/1-byte buffer_load with OOB=0 and no s_waitcnt."""
    if bpe == 4:
        context.buffer_load_dword(dst_vgpr, v_off, srd, 0, 0)
    elif bpe == 2:
        context.buffer_load_ushort(dst_vgpr, v_off, srd, 0, 0)
    elif bpe == 1:
        context.buffer_load_ubyte(dst_vgpr, v_off, srd, 0, 0)
    else:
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
    wt0, wt1 = config.wave_tiling[0], config.wave_tiling[1]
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

    # Disjoint VGPR destination arrays for hoisted A (wt0) and B (wt1)
    a_dst = [
        vgprs.v_perm_a[0][i]
        if (config.direct_to_vgpr_a and not config.trans_a)
        else vgprs.valu_a[0][0][i]
        for i in range(wt0)
    ]
    b_dst = [vgprs.valu_b[0][j][0] for j in range(wt1)]

    if config.direct_to_vgpr_a and not config.trans_a:
        valu_num_vgpr_a = max(1, wt0 // 2)
        pool = [
            vgprs.valu_a[b][0][c] + r
            for b in (0, 1)
            for c in range(4)
            for r in range(valu_num_vgpr_a)
        ]
        a_tmp = [
            [pool[i * num_regs_a + r] for r in range(num_regs_a)]
            for i in range(wt0)
        ]
    elif len(vgprs.valu_a) >= 2:
        a_tmp = [[vgprs.valu_a[1][0][i] + r for r in range(num_regs_a)] for i in range(wt0)]
    else:
        a_tmp = None

    if len(vgprs.valu_b) >= 2:
        b_tmp = [[vgprs.valu_b[1][j][0] + r for r in range(num_regs_b)] for j in range(wt1)]
    else:
        b_tmp = None

    # Scratch VGPRs (disjoint from a_dst / b_dst / a_tmp / b_tmp / w_row / w_col / wt_id)
    v_k_coord = Vgpr(vgprs.t_row)
    v_off = Vgpr(vgprs.t_col)
    v_tmp = Vgpr(vgprs.gl_offset_b[0][0])
    v_oob = Vgpr(vgprs.gl_offset_a[0][0])
    v_coord = Vgpr(vgprs.gl_data_b[0][0][0])
    v_k_stride = Vgpr(
        vgprs.valu_a[2][0][0] if config.direct_to_vgpr_a else vgprs.gl_data_a[0][0][0]
    )

    srd_a = SgprRange(sgprs.srd_a, 4)
    srd_b = SgprRange(sgprs.srd_b, 4)

    def _emit_a_voff(i: int, e: int, check_k: bool) -> None:
        context.v_lshrrev_b32(v_k_coord, log2_m_mfma, Vgpr(vgprs.wt_id))
        if k_per_lane_a > 1:
            context.v_mul_lo_u32(v_k_coord, v_k_coord, k_per_lane_a)
        if e > 0:
            context.v_add_u32(v_k_coord, v_k_coord, e)
        context.v_add_u32(v_k_coord, v_k_coord, Sgpr(sgprs.k_idx))

        if config.direct_to_vgpr_a and not config.trans_a:
            row_step = (i // 2) * config.wave_group[0] * (2 * m_mfma) + (i % 2)
        elif config.direct_to_vgpr_a:
            row_step = i * m_mfma
        else:
            row_step = i * config.wave_group[0] * m_mfma

        context.v_and_b32(v_off, m_mfma - 1, Vgpr(vgprs.wt_id))
        if config.direct_to_vgpr_a and not config.trans_a:
            context.v_lshlrev_b32(v_off, 1, v_off)
            context.v_lshlrev_b32(v_k_stride, 1, Vgpr(vgprs.w_row))
            context.v_add_u32(v_off, v_off, v_k_stride)
        elif config.direct_to_vgpr_a:
            context.v_mul_lo_u32(v_k_stride, Vgpr(vgprs.w_row), wt0)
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

        if check_k:
            context.v_cmp_gt_u32(Sgpr(sgprs.k), v_k_coord)
            context.v_cndmask_b32(v_off, v_oob, v_off)
        context.v_cmp_gt_u32(Sgpr(sgprs.m), v_coord)
        context.v_cndmask_b32(v_off, v_oob, v_off)

    def _emit_b_voff(j: int, e: int, check_k: bool) -> None:
        context.v_lshrrev_b32(v_k_coord, log2_n_mfma, Vgpr(vgprs.wt_id))
        if k_per_lane_b > 1:
            context.v_mul_lo_u32(v_k_coord, v_k_coord, k_per_lane_b)
        if e > 0:
            context.v_add_u32(v_k_coord, v_k_coord, e)
        context.v_add_u32(v_k_coord, v_k_coord, Sgpr(sgprs.k_idx))

        if config.vwb > 1:
            col_step = (j // config.vwb) * config.wave_group[1] * n_mfma * config.vwb + (j % config.vwb)
        else:
            col_step = j * config.wave_group[1] * n_mfma

        context.v_and_b32(v_off, n_mfma - 1, Vgpr(vgprs.wt_id))
        if config.vwb > 1 and not config.trans_b:
            context.v_mul_lo_u32(v_off, v_off, config.vwb)
        context.v_add_u32(v_off, v_off, Vgpr(vgprs.w_col))
        with state.alloc_tmp_sgpr(1) as stmp:
            context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_step)
            context.v_add_u32(v_off, v_off, stmp)

        context.v_mov_b32(v_coord, v_off)

        if not config.trans_b:
            context.v_mul_lo_u32(v_off, v_off, Sgpr(sgprs.stride_b_1))
            context.v_add_u32(v_off, v_off, v_k_coord)
        else:
            context.v_mul_lo_u32(v_k_stride, v_k_coord, Sgpr(sgprs.stride_b_1))
            context.v_add_u32(v_off, v_off, v_k_stride)
        if bpe_log_b > 0:
            context.v_lshlrev_b32(v_off, bpe_log_b, v_off)

        if check_k:
            context.v_cmp_gt_u32(Sgpr(sgprs.k), v_k_coord)
            context.v_cndmask_b32(v_off, v_oob, v_off)
        context.v_cmp_gt_u32(Sgpr(sgprs.n), v_coord)
        context.v_cndmask_b32(v_off, v_oob, v_off)

    def _emit_batched_elem_loads(check_k: bool, load_a: bool = True, load_b: bool = True) -> None:
        max_sub = max(elems_per_reg_a if load_a else 1, elems_per_reg_b if load_b else 1)
        for sub_idx in range(max_sub):
            if sub_idx == 0:
                if load_a:
                    for i in range(wt0):
                        for reg_idx in range(num_regs_a):
                            _emit_a_voff(i, reg_idx * elems_per_reg_a, check_k)
                            _emit_load_elem_async(
                                context, Vgpr(a_dst[i] + reg_idx), v_off, srd_a, bpe_a
                            )
                if load_b:
                    for j in range(wt1):
                        for reg_idx in range(num_regs_b):
                            _emit_b_voff(j, reg_idx * elems_per_reg_b, check_k)
                            _emit_load_elem_async(
                                context, Vgpr(b_dst[j] + reg_idx), v_off, srd_b, bpe_b
                            )
                context.s_waitcnt(vmcnt=0)
                if load_a and bpe_a < 4:
                    mask_a = 0xFFFF if bpe_a == 2 else 0xFF
                    for i in range(wt0):
                        for reg_idx in range(num_regs_a):
                            dst_v = Vgpr(a_dst[i] + reg_idx)
                            context.v_and_b32(dst_v, mask_a, dst_v)
                if load_b and bpe_b < 4:
                    mask_b = 0xFFFF if bpe_b == 2 else 0xFF
                    for j in range(wt1):
                        for reg_idx in range(num_regs_b):
                            dst_v = Vgpr(b_dst[j] + reg_idx)
                            context.v_and_b32(dst_v, mask_b, dst_v)
            else:
                can_batch = (not load_a or a_tmp is not None) and (not load_b or b_tmp is not None)
                if can_batch:
                    if load_a and sub_idx < elems_per_reg_a:
                        for i in range(wt0):
                            for reg_idx in range(num_regs_a):
                                _emit_a_voff(i, reg_idx * elems_per_reg_a + sub_idx, check_k)
                                _emit_load_elem_async(
                                    context, Vgpr(a_tmp[i][reg_idx]), v_off, srd_a, bpe_a
                                )
                    if load_b and sub_idx < elems_per_reg_b:
                        for j in range(wt1):
                            for reg_idx in range(num_regs_b):
                                _emit_b_voff(j, reg_idx * elems_per_reg_b + sub_idx, check_k)
                                _emit_load_elem_async(
                                    context, Vgpr(b_tmp[j][reg_idx]), v_off, srd_b, bpe_b
                                )
                    context.s_waitcnt(vmcnt=0)
                    if load_a and sub_idx < elems_per_reg_a:
                        shift_a = sub_idx * bpe_a * 8
                        for i in range(wt0):
                            for reg_idx in range(num_regs_a):
                                tmp_v = Vgpr(a_tmp[i][reg_idx])
                                dst_v = Vgpr(a_dst[i] + reg_idx)
                                context.v_lshlrev_b32(tmp_v, shift_a, tmp_v)
                                context.v_or_b32(dst_v, dst_v, tmp_v)
                    if load_b and sub_idx < elems_per_reg_b:
                        shift_b = sub_idx * bpe_b * 8
                        for j in range(wt1):
                            for reg_idx in range(num_regs_b):
                                tmp_v = Vgpr(b_tmp[j][reg_idx])
                                dst_v = Vgpr(b_dst[j] + reg_idx)
                                context.v_lshlrev_b32(tmp_v, shift_b, tmp_v)
                                context.v_or_b32(dst_v, dst_v, tmp_v)
                else:
                    if load_a and sub_idx < elems_per_reg_a:
                        shift_a = sub_idx * bpe_a * 8
                        for i in range(wt0):
                            for reg_idx in range(num_regs_a):
                                _emit_a_voff(i, reg_idx * elems_per_reg_a + sub_idx, check_k)
                                _emit_load_elem_async(context, v_tmp, v_off, srd_a, bpe_a)
                                context.s_waitcnt(vmcnt=0)
                                context.v_lshlrev_b32(v_tmp, shift_a, v_tmp)
                                dst_v = Vgpr(a_dst[i] + reg_idx)
                                context.v_or_b32(dst_v, dst_v, v_tmp)
                    if load_b and sub_idx < elems_per_reg_b:
                        shift_b = sub_idx * bpe_b * 8
                        for j in range(wt1):
                            for reg_idx in range(num_regs_b):
                                _emit_b_voff(j, reg_idx * elems_per_reg_b + sub_idx, check_k)
                                _emit_load_elem_async(context, v_tmp, v_off, srd_b, bpe_b)
                                context.s_waitcnt(vmcnt=0)
                                context.v_lshlrev_b32(v_tmp, shift_b, v_tmp)
                                dst_v = Vgpr(b_dst[j] + reg_idx)
                                context.v_or_b32(dst_v, dst_v, v_tmp)

    def _emit_vec_load(dst_base: int, num_regs: int, srd: SgprRange) -> None:
        if num_regs == 2:
            context.buffer_load_dwordx2(VgprRange(dst_base, 2), v_off, srd, 0, 0)
        elif num_regs == 1:
            context.buffer_load_dword(Vgpr(dst_base), v_off, srd, 0, 0)
        else:
            for r in range(num_regs):
                if r > 0:
                    context.v_add_u32(v_off, v_off, 4)
                context.buffer_load_dword(Vgpr(dst_base + r), v_off, srd, 0, 0)

    # Materialize 0x7FFFFFFF in a VGPR before the loop (v_cndmask_b32 cannot use a 32-bit literal with vcc)
    context.label(lbl("tail_k_loop_init"))
    context.v_mov_b32(v_oob, 0x7FFFFFFF)
    context.label(lbl("tail_k_loop"))
    context.comment("tail_k_loop: hoisted batched / vectorized K-residual MFMA step")

    use_vec_a = config.trans_a and bpe_a < 4
    use_vec_b = (not config.trans_b) and bpe_b < 4

    if use_vec_a or use_vec_b:
        with state.alloc_tmp_sgpr(1) as stmp:
            context.s_add_i32(stmp, Sgpr(sgprs.k_idx), k_mfma)
            context.s_cmp_le_u32(stmp, Sgpr(sgprs.k))
        context.s_cbranch_scc0(lbl("tail_k_partial"))

        if use_vec_a:
            for i in range(wt0):
                _emit_a_voff(i, 0, check_k=False)
                _emit_vec_load(a_dst[i], num_regs_a, srd_a)
        if use_vec_b:
            for j in range(wt1):
                _emit_b_voff(j, 0, check_k=False)
                _emit_vec_load(b_dst[j], num_regs_b, srd_b)
        if not use_vec_a or not use_vec_b:
            _emit_batched_elem_loads(
                check_k=False, load_a=not use_vec_a, load_b=not use_vec_b
            )
        else:
            context.s_waitcnt(vmcnt=0)
        context.s_branch(lbl("tail_k_mfma"))

        context.label(lbl("tail_k_partial"))
        _emit_batched_elem_loads(check_k=True, load_a=True, load_b=True)
        context.label(lbl("tail_k_mfma"))
    else:
        _emit_batched_elem_loads(check_k=True, load_a=True, load_b=True)

    context.s_nop(2)
    for j in range(wt1):
        src_b = VgprRange(b_dst[j], num_regs_b) if num_regs_b > 1 else Vgpr(b_dst[j])
        for i in range(wt0):
            src_a = VgprRange(a_dst[i], num_regs_a) if num_regs_a > 1 else Vgpr(a_dst[i])
            acc = AccVgprRange(agprs.arpgs[j][i], agprs.num_reg_per_thread)
            context.mfma_inst(config.mfma, config.a_type, config.b_type)(
                acc, src_a, src_b, acc
            )

    context.s_add_i32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k_idx), k_mfma)
    context.s_cmp_lt_u32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k))
    context.s_cbranch_scc1(lbl("tail_k_loop"))

    context.label(lbl("tail_k_done"))
