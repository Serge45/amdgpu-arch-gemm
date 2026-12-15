from __future__ import annotations
from typing import TYPE_CHECKING
import math
from generator.isa import GpuContext, Vgpr, Sgpr, AccVgpr, VgprRange, SgprRange
from generator.config import DataType, GemmSolutionConfig, GemmOptimizations, datatype_size

if TYPE_CHECKING:
    from generator.prologue import KernelState


def _emit_acc_scale(
    context: GpuContext,
    regs: list[Vgpr],
    a_type: DataType,
    cd_type: DataType,
    alpha_sgpr: Sgpr,
) -> None:
    """Convert INT32 accumulators to FP32 if needed and apply alpha scaling."""
    if a_type == DataType.INT8:
        if cd_type == DataType.INT32:
            return
        for v in regs:
            context.v_cvt_f32_i32(v, v)
    for v in regs:
        context.v_mul_f32(v, v, alpha_sgpr)


def _emit_unpack_c(
    context: GpuContext,
    base_reg: int,
    num_regs: int,
    cd_type: DataType,
) -> None:
    """Unpack packed 16-bit C elements (FP16 or BF16) in-place into FP32 VGPRs."""
    if cd_type in (DataType.FP32, DataType.INT32):
        return
    if cd_type not in (DataType.FP16, DataType.BF16):
        raise ValueError(f"Unsupported cd_type for C unpack: {cd_type}")
    for l in range(0, num_regs, 4):
        c0, c1, c2, c3 = Vgpr(base_reg + l), Vgpr(base_reg + l + 1), Vgpr(base_reg + l + 2), Vgpr(base_reg + l + 3)
        if cd_type == DataType.FP16:
            context.v_lshrrev_b32(c3, 16, c1)
            context.v_cvt_f32_f16(c3, c3)
            context.v_cvt_f32_f16(c2, c1)
            context.v_lshrrev_b32(c1, 16, c0)
            context.v_cvt_f32_f16(c1, c1)
            context.v_cvt_f32_f16(c0, c0)
        else:
            context.v_and_b32(c3, 0xFFFF0000, c1)
            context.v_lshlrev_b32(c2, 16, c1)
            context.v_and_b32(c1, 0xFFFF0000, c0)
            context.v_lshlrev_b32(c0, 16, c0)


def _emit_pack_d(
    context: GpuContext,
    base_reg: int,
    num_regs: int,
    cd_type: DataType,
    scratch_v: Vgpr,
    alloc_tmp_sgpr,
) -> None:
    """Pack FP32 accumulator VGPRs in-place into packed FP16 or RNE BF16 dwords."""
    if cd_type in (DataType.FP32, DataType.INT32):
        return
    if cd_type == DataType.FP16:
        for l in range(0, num_regs, 4):
            context.v_cvt_pkrtz_f16_f32(Vgpr(base_reg + l), Vgpr(base_reg + l), Vgpr(base_reg + l + 1))
            context.v_cvt_pkrtz_f16_f32(Vgpr(base_reg + l + 1), Vgpr(base_reg + l + 2), Vgpr(base_reg + l + 3))
        return
    if cd_type == DataType.BF16:
        with alloc_tmp_sgpr(1) as s_perm:
            context.s_mov_b32(s_perm, 0x07060302)
            for l in range(0, num_regs, 4):
                for r in range(4):
                    v = Vgpr(base_reg + l + r)
                    context.v_lshrrev_b32(scratch_v, 16, v)
                    context.v_and_b32(scratch_v, 1, scratch_v)
                    context.v_add_u32(v, 0x7FFF, v)
                    context.v_add_u32(v, scratch_v, v)
                context.v_perm_b32(Vgpr(base_reg + l), Vgpr(base_reg + l + 1), Vgpr(base_reg + l), s_perm)
                context.v_perm_b32(Vgpr(base_reg + l + 1), Vgpr(base_reg + l + 3), Vgpr(base_reg + l + 2), s_perm)
        return
    raise ValueError(f"Unsupported cd_type for D pack: {cd_type}")


def _emit_activation(
    context: GpuContext,
    regs: list[Vgpr],
    activation: str,
    scratch_regs: Vgpr | list[Vgpr],
) -> None:
    """Emit in-place fused epilogue activation over a list of FP32 accumulator VGPRs."""
    if activation == "none":
        return
    if activation == "relu":
        for v in regs:
            context.v_max_f32(v, 0.0, v)
        return
    if activation in ("silu", "gelu"):
        # silu(x) = x / (1 + 2^(-log2(e) * x))
        # gelu(x) ~= x / (1 + 2^(-1.702 * log2(e) * x))
        scratch_list = [scratch_regs] if isinstance(scratch_regs, Vgpr) else list(scratch_regs)
        batch = len(scratch_list)
        neg_scale = -1.44269504 if activation == "silu" else -2.45546696
        for offset in range(0, len(regs), batch):
            chunk = regs[offset : offset + batch]
            k = len(chunk)
            for idx, v in enumerate(chunk):
                context.v_mul_f32(scratch_list[idx], neg_scale, v)
            for idx in range(k):
                context.v_exp_f32(scratch_list[idx], scratch_list[idx])
            if k == 1:
                context.s_nop(0)
            for idx in range(k):
                context.v_add_f32(scratch_list[idx], 1.0, scratch_list[idx])
            for idx in range(k):
                context.v_rcp_f32(scratch_list[idx], scratch_list[idx])
            if k == 1:
                context.s_nop(0)
            for idx, v in enumerate(chunk):
                context.v_mul_f32(v, v, scratch_list[idx])
        return
    raise ValueError(f"Unsupported activation: {activation}")


def emit_epilogue_stage(state: "KernelState") -> None:
    """Emit alpha/beta, SRD_C/SRD_D, and C/D global offset setup, then emit the epilogue."""
    context = state.context
    config = state.config
    sgprs = state.sgprs

    # Drain any speculative in-flight VMEM loads from mainloop/prefetch before
    # epilogue (DP / Split-K / Stream-K) reuses gl_data VGPRs as staging slots.
    context.s_waitcnt(vmcnt=0)

    has_sk = state.meta.argument_num_sgpr >= 26
    if has_sk:
        context.s_cmp_gt_u32(Sgpr(sgprs.kern_args + 25), 0)
        context.s_cbranch_scc0(state.lbl("sk_epilogue_skip"))
        context.s_cmp_gt_u32(Sgpr(sgprs.sk_k_tile_start), 0)
        context.s_cbranch_scc0(state.lbl("sk_not_producer"))
        with state.alloc_tmp_sgpr(3) as stmp_tri:
            context.s_long_branch(stmp_tri, state.lbl("sk_producer"))
        context.label(state.lbl("sk_not_producer"))
        context.s_cmp_lt_u32(Sgpr(sgprs.sk_k_tile_end), Sgpr(sgprs.sk_k_tiles))
        context.s_cbranch_scc0(state.lbl("sk_not_consumer"))
        with state.alloc_tmp_sgpr(3) as stmp_tri:
            context.s_long_branch(stmp_tri, state.lbl("sk_consumer"))
        context.label(state.lbl("sk_not_consumer"))
        context.s_branch(state.lbl("epilogue_normal_start"))
        context.label(state.lbl("sk_epilogue_skip"))

    if state.meta.argument_num_sgpr >= 20:
        context.s_cmp_gt_u32(Sgpr(sgprs.kern_args + 19), 1)
        context.s_cbranch_scc1(state.lbl("epilogue_split_k"))

    if has_sk:
        context.label(state.lbl("epilogue_normal_start"))

    context.s_mov_b32(Sgpr(sgprs.alpha), Sgpr(sgprs.kern_args + 15))
    context.s_mov_b32(Sgpr(sgprs.beta), Sgpr(sgprs.kern_args + 16))
    context.comment("setup srd{c, d}")
    context.s_mov_b64(SgprRange(sgprs.srd_c, 2), SgprRange(sgprs.kern_args + 4, 2))
    context.s_mov_b64(SgprRange(sgprs.srd_d, 2), SgprRange(sgprs.kern_args + 6, 2))
    context.s_mov_b32(Sgpr(sgprs.srd_c + 3), 0x20000)
    context.s_mov_b32(Sgpr(sgprs.srd_d + 3), 0x20000)
    context.s_mov_b32(Sgpr(sgprs.srd_c + 2), Sgpr(sgprs.n))
    context.s_mul_i32(
        Sgpr(sgprs.srd_c + 2), Sgpr(sgprs.srd_c + 2), Sgpr(sgprs.stride_c_1)
    )
    context.s_mul_i32(
        Sgpr(sgprs.srd_c + 2), Sgpr(sgprs.srd_c + 2), datatype_size(config.cd_type)
    )
    context.s_mov_b32(Sgpr(sgprs.srd_d + 2), Sgpr(sgprs.n))
    context.s_mul_i32(
        Sgpr(sgprs.srd_d + 2), Sgpr(sgprs.srd_d + 2), Sgpr(sgprs.stride_d_1)
    )
    context.s_mul_i32(
        Sgpr(sgprs.srd_d + 2), Sgpr(sgprs.srd_d + 2), datatype_size(config.cd_type)
    )
    # re-use
    gl_offset_c = sgprs.gl_offset_a
    gw_offset_d = sgprs.gl_offset_b
    context.s_mul_i32(
        Sgpr(gl_offset_c), Sgpr(sgprs.col_idx), Sgpr(sgprs.stride_c_1)
    )
    context.s_add_i32(Sgpr(gl_offset_c), Sgpr(gl_offset_c), Sgpr(sgprs.row_idx))
    context.s_mul_i32(
        Sgpr(gl_offset_c), Sgpr(gl_offset_c), datatype_size(config.cd_type)
    )
    context.s_mul_i32(
        Sgpr(gw_offset_d), Sgpr(sgprs.col_idx), Sgpr(sgprs.stride_d_1)
    )
    context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), Sgpr(sgprs.row_idx))
    context.s_mul_i32(
        Sgpr(gw_offset_d), Sgpr(gw_offset_d), datatype_size(config.cd_type)
    )

    with state.alloc_tmp_sgpr(1) as stmp:
        context.s_add_i32(stmp, Sgpr(sgprs.row_idx), config.tile_size[0])
        context.s_cmp_gt_u32(stmp, Sgpr(sgprs.m))
        context.s_cbranch_scc1(state.lbl("epilogue_edge"))
        context.s_add_i32(stmp, Sgpr(sgprs.col_idx), config.tile_size[1])
        context.s_cmp_gt_u32(stmp, Sgpr(sgprs.n))
        context.s_cbranch_scc1(state.lbl("epilogue_edge"))

    emit_epilogue(
        context=context,
        config=config,
        opt=state.opt,
        arch=state.arch,
        sgprs=sgprs,
        vgprs=state.vgprs,
        agprs=state.agprs,
        gw_offset_d=gw_offset_d,
        gl_offset_c=gl_offset_c,
        alloc_tmp_sgpr=state.alloc_tmp_sgpr,
        lbl=state.lbl,
        has_sk=has_sk,
    )
    _emit_epilogue_edge(state)
    if state.meta.argument_num_sgpr >= 20:
        _emit_epilogue_split_k(state)
    if has_sk:
        _emit_epilogue_stream_k(state)


def _emit_epilogue_exit(context: GpuContext, sgprs, alloc_tmp_sgpr, lbl, has_sk: bool, tag: str) -> None:
    if has_sk:
        context.s_cmp_gt_u32(Sgpr(sgprs.kern_args + 25), 0)
        context.s_cbranch_scc0(lbl(f"{tag}_endpgm"))
        context.s_barrier()
        with alloc_tmp_sgpr(3) as stmp_tri:
            context.s_long_branch(stmp_tri, lbl("sk_tile_fetch"))
        context.label(lbl(f"{tag}_endpgm"))
    context.s_endpgm()


def _emit_epilogue_stream_k(state: "KernelState") -> None:
    """Single-pass Stream-K producer/consumer workspace reduction with self-resetting coherent flags."""
    context = state.context
    config = state.config
    sgprs = state.sgprs
    vgprs = state.vgprs
    agprs = state.agprs
    lbl = state.lbl

    slice_bytes = config.tile_size[0] * config.tile_size[1] * 4
    chunk_stride_bytes = config.num_workitems * 16
    load_slots = [vgprs.valu_c[0][0], vgprs.valu_d[0][0]]
    pool_start = (vgprs.valu_acc[0][0] + agprs.num_reg_per_thread + 3) // 4 * 4
    while len(load_slots) < 6 and pool_start + 4 <= context.vgpr_counter:
        load_slots.append(pool_start)
        pool_start += 4
    prod_slots = (load_slots + [vgprs.valu_acc[0][0]])[:6]
    chunks = [
        acc_base + blk
        for col in agprs.arpgs
        for acc_base in col
        for blk in range(0, agprs.num_reg_per_thread, 4)
    ]
    is_gfx94x = "gfx94" in state.arch or "gfx95" in state.arch
    coh_kw = {"sc0": is_gfx94x, "sc1": is_gfx94x, "glc": not is_gfx94x, "slc": not is_gfx94x}

    # ---------------- Producer ----------------
    context.label(lbl("sk_producer"))
    context.comment("Stream-K producer: store raw accumulators to skWorkspace[sk_pid] and signal skFlags[sk_pid]")
    with state.alloc_tmp_sgpr(3) as stmp_tri:
        s_lo, s_hi, s_off = stmp_tri.split(1)
        context.s_mul_i32(s_lo, Sgpr(sgprs.sk_pid), slice_bytes)
        context.s_mul_hi_u32(s_hi, Sgpr(sgprs.sk_pid), slice_bytes)
        context.s_add_u32(Sgpr(sgprs.srd_d), Sgpr(sgprs.kern_args + 20), s_lo)
        context.s_addc_u32(Sgpr(sgprs.srd_d + 1), Sgpr(sgprs.kern_args + 21), s_hi)
        context.s_mov_b32(Sgpr(sgprs.srd_d + 2), slice_bytes)
        context.s_mov_b32(Sgpr(sgprs.srd_d + 3), 0x20000)

        v_off = Vgpr(vgprs.gl_offset_d[0][0])
        context.v_lshlrev_b32(v_off, 4, Vgpr(vgprs.t_id))
        context.s_mov_b32(s_off, 0)
        for store_idx, acc_base_blk in enumerate(chunks):
            if store_idx >= len(prod_slots):
                context.s_waitcnt(vmcnt=len(prod_slots) - 1)
            slot_base = prod_slots[store_idx % len(prod_slots)]
            for r in range(4):
                context.v_accvgpr_read_b32(
                    Vgpr(slot_base + r), AccVgpr(acc_base_blk + r)
                )
            context.buffer_store_dwordx4(
                VgprRange(slot_base, 4),
                v_off,
                SgprRange(sgprs.srd_d, 4),
                s_off,
                0,
                **coh_kw,
            )
            context.s_add_i32(s_off, s_off, chunk_stride_bytes)

    context.s_waitcnt(vmcnt=0)
    context.s_barrier()

    # Publish flag[sk_pid] = sk_k_tile_end - sk_k_tile_start from thread 0 only
    context.s_mov_b64(SgprRange(sgprs.srd_c, 2), SgprRange(sgprs.kern_args + 22, 2))
    context.s_lshl_b32(Sgpr(sgprs.srd_c + 2), Sgpr(sgprs.kern_args + 25), 2)
    context.s_mov_b32(Sgpr(sgprs.srd_c + 3), 0x20000)
    v_flag_off = Vgpr(vgprs.gl_offset_c[0][0])
    v_flag_val = Vgpr(vgprs.valu_c[0][0])
    v_oob = Vgpr(vgprs.gl_offset_d[0][0])
    with state.alloc_tmp_sgpr(1) as stmp:
        context.s_sub_i32(stmp, Sgpr(sgprs.sk_k_tile_end), Sgpr(sgprs.sk_k_tile_start))
        context.v_mov_b32(v_flag_val, stmp)
    context.v_lshlrev_b32(v_flag_off, 2, Sgpr(sgprs.sk_pid))
    context.v_mov_b32(v_oob, 0x7FFFFFFF)
    context.v_cmp_gt_u32(1, Vgpr(vgprs.t_id))
    context.v_cndmask_b32(v_flag_off, v_oob, v_flag_off)
    context.buffer_store_dword(
        v_flag_val,
        v_flag_off,
        SgprRange(sgprs.srd_c, 4),
        0,
        0,
        **coh_kw,
    )
    context.s_waitcnt(vmcnt=0)
    context.s_barrier()
    with state.alloc_tmp_sgpr(3) as stmp_tri:
        context.s_long_branch(stmp_tri, lbl("sk_tile_fetch"))

    # ---------------- Consumer ----------------
    context.label(lbl("sk_consumer"))
    context.comment("Stream-K consumer: wait on peers, accumulate partials, reset flags, then normal epilogue")
    context.s_mov_b64(SgprRange(sgprs.srd_c, 2), SgprRange(sgprs.kern_args + 22, 2))
    context.s_lshl_b32(Sgpr(sgprs.srd_c + 2), Sgpr(sgprs.kern_args + 25), 2)
    context.s_mov_b32(Sgpr(sgprs.srd_c + 3), 0x20000)

    with state.alloc_tmp_sgpr(3) as stmp_tri:
        s_acc_tiles, s_peer_pid, s_flag_val = stmp_tri.split(1)
        context.s_mov_b32(s_acc_tiles, Sgpr(sgprs.sk_k_tile_end))
        context.s_add_i32(s_peer_pid, Sgpr(sgprs.sk_pid), 1)

        context.label(lbl("sk_consume_loop"))
        context.label(lbl("sk_spin"))
        v_flag_off = Vgpr(vgprs.gl_offset_c[0][0])
        v_flag_val = Vgpr(vgprs.valu_c[0][0])
        context.v_lshlrev_b32(v_flag_off, 2, s_peer_pid)
        context.buffer_load_dword(
            v_flag_val,
            v_flag_off,
            SgprRange(sgprs.srd_c, 4),
            0,
            0,
            **coh_kw,
        )
        context.s_waitcnt(vmcnt=0)
        context.v_readfirstlane_b32(s_flag_val, v_flag_val)
        context.s_cmp_eq_u32(s_flag_val, 0)
        context.s_cbranch_scc0(lbl("sk_peer_ready"))
        context.s_sleep(1)
        context.s_branch(lbl("sk_spin"))

        context.label(lbl("sk_peer_ready"))
        with state.alloc_tmp_sgpr(3) as ws_tri:
            s_lo, s_hi, s_off = ws_tri.split(1)
            context.s_mul_i32(s_lo, s_peer_pid, slice_bytes)
            context.s_mul_hi_u32(s_hi, s_peer_pid, slice_bytes)
            context.s_add_u32(Sgpr(sgprs.srd_d), Sgpr(sgprs.kern_args + 20), s_lo)
            context.s_addc_u32(Sgpr(sgprs.srd_d + 1), Sgpr(sgprs.kern_args + 21), s_hi)
            context.s_mov_b32(Sgpr(sgprs.srd_d + 2), slice_bytes)
            context.s_mov_b32(Sgpr(sgprs.srd_d + 3), 0x20000)

            v_off = Vgpr(vgprs.gl_offset_d[0][0])
            context.v_lshlrev_b32(v_off, 4, Vgpr(vgprs.t_id))
            context.s_mov_b32(s_off, 0)
            num_chunks = len(chunks)
            n_slots = min(len(load_slots), num_chunks)
            for k in range(n_slots):
                context.buffer_load_dwordx4(
                    VgprRange(load_slots[k], 4),
                    v_off,
                    SgprRange(sgprs.srd_d, 4),
                    s_off,
                    0,
                    **coh_kw,
                )
                context.s_add_i32(s_off, s_off, chunk_stride_bytes)
            for idx, acc_base_blk in enumerate(chunks):
                in_flight_after = min(n_slots - 1, num_chunks - 1 - idx)
                context.s_waitcnt(vmcnt=in_flight_after)
                slot_base = load_slots[idx % n_slots]
                for r in range(4):
                    v_acc_r = Vgpr(vgprs.valu_acc[0][0] + r)
                    v_peer_r = Vgpr(slot_base + r)
                    context.v_accvgpr_read_b32(v_acc_r, AccVgpr(acc_base_blk + r))
                    if config.cd_type == DataType.INT32:
                        context.v_add_u32(v_acc_r, v_acc_r, v_peer_r)
                    else:
                        context.v_add_f32(v_acc_r, v_acc_r, v_peer_r)
                    context.v_accvgpr_write_b32(AccVgpr(acc_base_blk + r), v_acc_r)
                if idx + n_slots < num_chunks:
                    context.buffer_load_dwordx4(
                        VgprRange(slot_base, 4),
                        v_off,
                        SgprRange(sgprs.srd_d, 4),
                        s_off,
                        0,
                        **coh_kw,
                    )
                    context.s_add_i32(s_off, s_off, chunk_stride_bytes)

        context.s_barrier()
        # Reset skFlags[s_peer_pid] = 0 from thread 0
        v_oob = Vgpr(vgprs.gl_offset_d[0][0])
        context.v_mov_b32(v_flag_val, 0)
        context.v_lshlrev_b32(v_flag_off, 2, s_peer_pid)
        context.v_mov_b32(v_oob, 0x7FFFFFFF)
        context.v_cmp_gt_u32(1, Vgpr(vgprs.t_id))
        context.v_cndmask_b32(v_flag_off, v_oob, v_flag_off)
        context.buffer_store_dword(
            v_flag_val,
            v_flag_off,
            SgprRange(sgprs.srd_c, 4),
            0,
            0,
            **coh_kw,
        )
        context.s_waitcnt(vmcnt=0)

        context.s_add_i32(s_acc_tiles, s_acc_tiles, s_flag_val)
        context.s_add_i32(s_peer_pid, s_peer_pid, 1)
        context.s_cmp_lt_u32(s_acc_tiles, Sgpr(sgprs.sk_k_tiles))
        context.s_cbranch_scc1(lbl("sk_consume_loop"))

    context.s_nop(1)
    with state.alloc_tmp_sgpr(3) as stmp_tri:
        context.s_long_branch(stmp_tri, lbl("epilogue_normal_start"))


def _emit_epilogue_split_k(state: "KernelState") -> None:
    """Write raw FP32/INT32 accumulators to wg_id_z workspace slice (no alpha/beta/activation)."""
    context = state.context
    config = state.config
    sgprs = state.sgprs
    vgprs = state.vgprs
    agprs = state.agprs
    lbl = state.lbl

    m_mfma, n_mfma, _, _ = config.mfma
    v_m = Vgpr(vgprs.t_row)
    v_n = Vgpr(vgprs.t_col)
    v_scratch = Vgpr(vgprs.gl_offset_c[0][0])
    v_off = Vgpr(vgprs.gl_offset_d[0][0])

    context.label(lbl("epilogue_split_k"))
    context.comment("Split-K workspace store (FP32/INT32 partial sums)")
    with state.alloc_tmp_sgpr(3) as stmp_tri:
        s_slice, s_lo, s_hi = stmp_tri.split(1)
        context.s_mul_i32(s_slice, Sgpr(sgprs.n), Sgpr(sgprs.stride_d_1))
        context.s_lshl_b32(s_slice, s_slice, 2)
        context.s_mul_i32(s_lo, Sgpr(sgprs.wg_id_z), s_slice)
        context.s_mul_hi_u32(s_hi, Sgpr(sgprs.wg_id_z), s_slice)
        context.s_add_u32(Sgpr(sgprs.srd_d), Sgpr(sgprs.kern_args + 6), s_lo)
        context.s_addc_u32(Sgpr(sgprs.srd_d + 1), Sgpr(sgprs.kern_args + 7), s_hi)
        context.s_mov_b32(Sgpr(sgprs.srd_d + 2), s_slice)
        context.s_mov_b32(Sgpr(sgprs.srd_d + 3), 0x20000)

    def _emit_col_coord(j: int) -> None:
        if config.vwb > 1:
            col_step = (j // config.vwb) * config.wave_group[1] * n_mfma * config.vwb + (j % config.vwb)
        else:
            col_step = j * config.wave_group[1] * n_mfma
        context.v_and_b32(v_n, n_mfma - 1, Vgpr(vgprs.wt_id))
        if config.vwb > 1 and not config.trans_b:
            context.v_mul_lo_u32(v_n, v_n, config.vwb)
        context.v_add_u32(v_n, v_n, Vgpr(vgprs.w_col))
        with state.alloc_tmp_sgpr(1) as stmp:
            context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_step)
            context.v_add_u32(v_n, v_n, stmp)

    def _row_step(i: int) -> int:
        if config.direct_to_vgpr_a and not config.trans_a:
            return (i // 2) * config.wave_group[0] * (2 * m_mfma) + (i % 2)
        if config.direct_to_vgpr_a:
            return i * m_mfma
        return i * config.wave_group[0] * m_mfma

    use_vec = m_mfma == 16 and not (config.direct_to_vgpr_a and not config.trans_a)
    if use_vec:
        with state.alloc_tmp_sgpr(1) as stmp:
            context.s_add_i32(stmp, Sgpr(sgprs.row_idx), config.tile_size[0])
            context.s_cmp_gt_u32(stmp, Sgpr(sgprs.m))
            context.s_cbranch_scc1(lbl("epilogue_split_k_edge"))
            context.s_add_i32(stmp, Sgpr(sgprs.col_idx), config.tile_size[1])
            context.s_cmp_gt_u32(stmp, Sgpr(sgprs.n))
            context.s_cbranch_scc1(lbl("epilogue_split_k_edge"))

        slots = [vgprs.valu_c[0][0], vgprs.valu_d[0][0], vgprs.valu_acc[0][0]]
        store_idx = 0
        for j, col in enumerate(agprs.arpgs):
            _emit_col_coord(j)
            for i, acc_base in enumerate(col):
                context.v_lshrrev_b32(v_m, 4, Vgpr(vgprs.wt_id))
                context.v_mul_lo_u32(v_m, v_m, 4)
                if config.direct_to_vgpr_a:
                    context.v_mul_lo_u32(v_scratch, Vgpr(vgprs.w_row), config.wave_tiling[0])
                    context.v_add_u32(v_m, v_m, v_scratch)
                else:
                    context.v_add_u32(v_m, v_m, Vgpr(vgprs.w_row))
                with state.alloc_tmp_sgpr(1) as stmp:
                    context.s_add_i32(stmp, Sgpr(sgprs.row_idx), _row_step(i))
                    context.v_add_u32(v_m, v_m, stmp)

                context.v_mul_lo_u32(v_off, v_n, Sgpr(sgprs.stride_d_1))
                context.v_add_u32(v_off, v_off, v_m)
                context.v_lshlrev_b32(v_off, 2, v_off)

                if store_idx >= len(slots):
                    context.s_waitcnt(vmcnt=len(slots) - 1)
                slot_base = slots[store_idx % len(slots)]
                for r in range(4):
                    context.v_accvgpr_read_b32(Vgpr(slot_base + r), AccVgpr(acc_base + r))
                context.buffer_store_dwordx4(
                    VgprRange(slot_base, 4),
                    v_off,
                    SgprRange(sgprs.srd_d, 4),
                    0,
                    0,
                )
                store_idx += 1
        context.s_waitcnt(vmcnt=0)
        context.s_endpgm()

    context.label(lbl("epilogue_split_k_edge"))
    v_oob = Vgpr(vgprs.valu_c[0][0])
    context.v_mov_b32(v_oob, 0x7FFFFFFF)
    num_acc_slots = min(4, agprs.num_reg_per_thread)
    acc_slots = [vgprs.valu_d[0][0] + k for k in range(num_acc_slots)]
    store_idx = 0
    for j, col in enumerate(agprs.arpgs):
        _emit_col_coord(j)
        for i, acc_base in enumerate(col):
            row_step = _row_step(i)
            for r in range(agprs.num_reg_per_thread):
                if config.direct_to_vgpr_a and not config.trans_a:
                    context.v_lshrrev_b32(v_m, 4, Vgpr(vgprs.wt_id))
                    context.v_mul_lo_u32(v_m, v_m, 8)
                    if r > 0:
                        context.v_add_u32(v_m, v_m, r * 2)
                    context.v_lshlrev_b32(v_scratch, 1, Vgpr(vgprs.w_row))
                    context.v_add_u32(v_m, v_m, v_scratch)
                elif m_mfma == 16:
                    context.v_lshrrev_b32(v_m, 4, Vgpr(vgprs.wt_id))
                    context.v_mul_lo_u32(v_m, v_m, 4)
                    if r > 0:
                        context.v_add_u32(v_m, v_m, r)
                    if config.direct_to_vgpr_a:
                        context.v_mul_lo_u32(v_scratch, Vgpr(vgprs.w_row), config.wave_tiling[0])
                        context.v_add_u32(v_m, v_m, v_scratch)
                    else:
                        context.v_add_u32(v_m, v_m, Vgpr(vgprs.w_row))
                else:
                    block = r // 4
                    sub = r % 4
                    context.v_lshrrev_b32(v_m, 5, Vgpr(vgprs.wt_id))
                    context.v_mul_lo_u32(v_m, v_m, 4)
                    const_off = block * 8 + sub
                    if const_off > 0:
                        context.v_add_u32(v_m, v_m, const_off)
                    context.v_add_u32(v_m, v_m, Vgpr(vgprs.w_row))

                with state.alloc_tmp_sgpr(1) as stmp:
                    context.s_add_i32(stmp, Sgpr(sgprs.row_idx), row_step)
                    context.v_add_u32(v_m, v_m, stmp)

                context.v_mul_lo_u32(v_off, v_n, Sgpr(sgprs.stride_d_1))
                context.v_add_u32(v_off, v_off, v_m)
                context.v_lshlrev_b32(v_off, 2, v_off)
                context.v_cmp_gt_u32(Sgpr(sgprs.m), v_m)
                context.v_cndmask_b32(v_off, v_oob, v_off)
                context.v_cmp_gt_u32(Sgpr(sgprs.n), v_n)
                context.v_cndmask_b32(v_off, v_oob, v_off)

                if store_idx >= num_acc_slots:
                    context.s_waitcnt(vmcnt=num_acc_slots - 1)
                v_acc = Vgpr(acc_slots[store_idx % num_acc_slots])
                context.v_accvgpr_read_b32(v_acc, AccVgpr(acc_base + r))
                context.buffer_store_dword(v_acc, v_off, SgprRange(sgprs.srd_d, 4), 0, 0)
                store_idx += 1

    context.s_waitcnt(vmcnt=0)
    context.s_endpgm()


def _emit_epilogue_edge(state: "KernelState") -> None:
    """Element-wise M/N-guarded epilogue for edge workgroups (0 overhead on interior WGs)."""
    context = state.context
    config = state.config
    sgprs = state.sgprs
    vgprs = state.vgprs
    agprs = state.agprs
    lbl = state.lbl

    m_mfma, n_mfma, _, _ = config.mfma
    bpe_cd = datatype_size(config.cd_type)
    bpe_log_cd = int(math.log2(bpe_cd))

    v_m = Vgpr(vgprs.t_row)
    v_n = Vgpr(vgprs.t_col)
    v_off = Vgpr(vgprs.gl_offset_b[0][0])
    v_oob = Vgpr(vgprs.gl_offset_a[0][0])
    v_acc = Vgpr(vgprs.valu_b[0][0][0])
    v_c = Vgpr(
        vgprs.v_perm_a[0][0]
        if (config.direct_to_vgpr_a and not config.trans_a)
        else vgprs.valu_a[0][0][0]
    )

    context.label(lbl("epilogue_edge"))
    context.comment("edge M/N guarded epilogue")
    context.v_mov_b32(v_oob, 0x7FFFFFFF)

    with state.alloc_tmp_sgpr(1) as stmp:
        context.s_and_b32(stmp, Sgpr(sgprs.beta), 0x7FFFFFFF)
        context.s_cmp_eq_u32(stmp, 0)
        context.s_cbranch_scc1(lbl("epilogue_edge_beta_zero"))

    def emit_edge_body(beta_zero: bool) -> None:
        v_scratch = Vgpr(vgprs.gl_data_b[0][0][0])
        if True:
            for j, col in enumerate(agprs.arpgs):
                if config.vwb > 1:
                    col_step = (j // config.vwb) * config.wave_group[1] * n_mfma * config.vwb + (j % config.vwb)
                else:
                    col_step = j * config.wave_group[1] * n_mfma

                context.v_and_b32(v_n, n_mfma - 1, Vgpr(vgprs.wt_id))
                if config.vwb > 1 and not config.trans_b:
                    context.v_mul_lo_u32(v_n, v_n, config.vwb)
                context.v_add_u32(v_n, v_n, Vgpr(vgprs.w_col))
                with state.alloc_tmp_sgpr(1) as stmp:
                    context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_step)
                    context.v_add_u32(v_n, v_n, stmp)

                for i, acc_base in enumerate(col):
                    if config.direct_to_vgpr_a and not config.trans_a:
                        row_step = (i // 2) * config.wave_group[0] * (2 * m_mfma) + (i % 2)
                    elif config.direct_to_vgpr_a:
                        row_step = i * m_mfma
                    else:
                        row_step = i * config.wave_group[0] * m_mfma

                    for r in range(agprs.num_reg_per_thread):
                        context.v_accvgpr_read_b32(v_acc, AccVgpr(acc_base + r))

                        if config.direct_to_vgpr_a and not config.trans_a:
                            context.v_lshrrev_b32(v_m, 4, Vgpr(vgprs.wt_id))
                            context.v_mul_lo_u32(v_m, v_m, 8)
                            if r > 0:
                                context.v_add_u32(v_m, v_m, r * 2)
                            context.v_lshlrev_b32(v_scratch, 1, Vgpr(vgprs.w_row))
                            context.v_add_u32(v_m, v_m, v_scratch)
                        elif m_mfma == 16:
                            context.v_lshrrev_b32(v_m, 4, Vgpr(vgprs.wt_id))
                            context.v_mul_lo_u32(v_m, v_m, 4)
                            if r > 0:
                                context.v_add_u32(v_m, v_m, r)
                            if config.direct_to_vgpr_a:
                                context.v_mul_lo_u32(v_scratch, Vgpr(vgprs.w_row), config.wave_tiling[0])
                                context.v_add_u32(v_m, v_m, v_scratch)
                            else:
                                context.v_add_u32(v_m, v_m, Vgpr(vgprs.w_row))
                        else:
                            block = r // 4
                            sub = r % 4
                            context.v_lshrrev_b32(v_m, 5, Vgpr(vgprs.wt_id))
                            context.v_mul_lo_u32(v_m, v_m, 4)
                            const_off = block * 8 + sub
                            if const_off > 0:
                                context.v_add_u32(v_m, v_m, const_off)
                            context.v_add_u32(v_m, v_m, Vgpr(vgprs.w_row))

                        with state.alloc_tmp_sgpr(1) as stmp:
                            context.s_add_i32(stmp, Sgpr(sgprs.row_idx), row_step)
                            context.v_add_u32(v_m, v_m, stmp)

                        _emit_acc_scale(context, [v_acc], config.a_type, config.cd_type, Sgpr(sgprs.alpha))

                        if not beta_zero:
                            context.v_mul_lo_u32(v_off, v_n, Sgpr(sgprs.stride_c_1))
                            context.v_add_u32(v_off, v_off, v_m)
                            if bpe_log_cd > 0:
                                context.v_lshlrev_b32(v_off, bpe_log_cd, v_off)
                            context.v_cmp_gt_u32(Sgpr(sgprs.m), v_m)
                            context.v_cndmask_b32(v_off, v_oob, v_off)
                            context.v_cmp_gt_u32(Sgpr(sgprs.n), v_n)
                            context.v_cndmask_b32(v_off, v_oob, v_off)
                            if bpe_cd == 4:
                                context.buffer_load_dword(v_c, v_off, SgprRange(sgprs.srd_c, 4), 0, 0)
                            else:
                                context.buffer_load_ushort(v_c, v_off, SgprRange(sgprs.srd_c, 4), 0, 0)
                            context.s_waitcnt(vmcnt=0)
                            if config.cd_type == DataType.FP16:
                                context.v_cvt_f32_f16(v_c, v_c)
                            elif config.cd_type == DataType.BF16:
                                context.v_lshlrev_b32(v_c, 16, v_c)
                            if config.cd_type == DataType.INT32:
                                context.v_add_u32(v_acc, v_acc, v_c)
                            else:
                                context.v_mul_f32(v_c, v_c, Sgpr(sgprs.beta))
                                context.v_add_f32(v_acc, v_acc, v_c)

                        _emit_activation(context, [v_acc], config.activation, v_scratch)

                        if config.cd_type == DataType.FP16:
                            context.v_cvt_pkrtz_f16_f32(v_acc, v_acc, v_acc)
                        elif config.cd_type == DataType.BF16:
                            context.v_lshrrev_b32(v_scratch, 16, v_acc)
                            context.v_and_b32(v_scratch, 1, v_scratch)
                            context.v_add_u32(v_acc, 0x7FFF, v_acc)
                            context.v_add_u32(v_acc, v_scratch, v_acc)
                            context.v_lshrrev_b32(v_acc, 16, v_acc)

                        context.v_mul_lo_u32(v_off, v_n, Sgpr(sgprs.stride_d_1))
                        context.v_add_u32(v_off, v_off, v_m)
                        if bpe_log_cd > 0:
                            context.v_lshlrev_b32(v_off, bpe_log_cd, v_off)
                        context.v_cmp_gt_u32(Sgpr(sgprs.m), v_m)
                        context.v_cndmask_b32(v_off, v_oob, v_off)
                        context.v_cmp_gt_u32(Sgpr(sgprs.n), v_n)
                        context.v_cndmask_b32(v_off, v_oob, v_off)

                        if bpe_cd == 4:
                            context.buffer_store_dword(v_acc, v_off, SgprRange(sgprs.srd_d, 4), 0, 0)
                        else:
                            context.buffer_store_short(v_acc, v_off, SgprRange(sgprs.srd_d, 4), 0, 0)

    emit_edge_body(beta_zero=False)
    context.s_branch(lbl("epilogue_edge_end"))

    context.label(lbl("epilogue_edge_beta_zero"))
    emit_edge_body(beta_zero=True)

    context.label(lbl("epilogue_edge_end"))
    context.s_waitcnt(vmcnt=0)
    _emit_epilogue_exit(context, sgprs, state.alloc_tmp_sgpr, lbl, state.meta.argument_num_sgpr >= 26, "epilogue_edge")


def emit_epilogue(
    context: GpuContext,
    config: GemmSolutionConfig,
    opt: GemmOptimizations,
    arch: str,
    sgprs,
    vgprs,
    agprs,
    gw_offset_d: int,
    gl_offset_c: int,
    alloc_tmp_sgpr,
    lbl,
    has_sk: bool = False,
) -> None:
    def gw_naive():
        for j, col in enumerate(vgprs.gl_offset_d):
            for i, row in enumerate(col):
                context.comment(f"gw_addr_{i}_{j}")
                with alloc_tmp_sgpr(1) as stmp:
                    vwb = config.vwb
                    context.v_and_b32(
                        Vgpr(vgprs.t_col), config.mfma[1] - 1, Vgpr(vgprs.wt_id)
                    )
                    if vwb > 1:
                        context.v_lshlrev_b32(
                            Vgpr(vgprs.t_col), int(math.log2(vwb)), Vgpr(vgprs.t_col)
                        )
                        col_base = (j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)
                        context.s_mov_b32(stmp, col_base)
                    else:
                        context.s_mov_b32(stmp, j * config.wave_group[1] * config.mfma[1])
                    context.v_add_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), stmp)
                    context.v_add_i32(
                        Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), Vgpr(vgprs.w_col)
                    )
                    if config.direct_to_vgpr_a and not config.trans_a:
                        W = config.wave_tiling[0]
                        context.v_lshrrev_b32(
                            Vgpr(vgprs.t_row),
                            int(math.log2(config.mfma[1])),
                            Vgpr(vgprs.wt_id),
                        )
                        context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4 * W, Vgpr(vgprs.t_row))
                        context.s_mov_b32(stmp, i)
                        context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                        vtmp = Vgpr(vgprs.valu_c[0][0])
                        context.v_mul_lo_u32(vtmp, W, Vgpr(vgprs.w_row))
                        context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
                    elif config.direct_to_vgpr_a:
                        context.v_lshrrev_b32(
                            Vgpr(vgprs.t_row),
                            int(math.log2(config.mfma[1])),
                            Vgpr(vgprs.wt_id),
                        )
                        context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
                        context.s_mov_b32(stmp, i * config.mfma[0])
                        context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                        vtmp = Vgpr(vgprs.valu_c[0][0])
                        context.v_mul_lo_u32(vtmp, config.wave_tiling[0], Vgpr(vgprs.w_row))
                        context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
                    else:
                        context.v_lshrrev_b32(
                            Vgpr(vgprs.t_row),
                            int(math.log2(config.mfma[1])),
                            Vgpr(vgprs.wt_id),
                        )
                        context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
                        context.s_mov_b32(stmp, i * config.wave_group[0] * config.mfma[0])
                        context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                        context.v_add_i32(
                            Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.w_row)
                        )
                    context.comment(f"setup voffset_c_{i}_{j}")
                    context.v_mul_lo_u32(
                        Vgpr(vgprs.gl_offset_c[j][i]),
                        Vgpr(vgprs.t_col),
                        Sgpr(sgprs.stride_c_1),
                    )
                    context.v_add_u32(
                        Vgpr(vgprs.gl_offset_c[j][i]),
                        Vgpr(vgprs.gl_offset_c[j][i]),
                        Vgpr(vgprs.t_row),
                    )
                    context.v_mul_lo_u32(
                        Vgpr(vgprs.gl_offset_c[j][i]),
                        Vgpr(vgprs.gl_offset_c[j][i]),
                        datatype_size(config.cd_type),
                    )
                    context.comment(f"setup voffset_d_{i}_{j}")
                    context.v_mul_lo_u32(
                        Vgpr(vgprs.gl_offset_d[j][i]),
                        Vgpr(vgprs.t_col),
                        Sgpr(sgprs.stride_d_1),
                    )
                    context.v_add_u32(
                        Vgpr(vgprs.gl_offset_d[j][i]),
                        Vgpr(vgprs.gl_offset_d[j][i]),
                        Vgpr(vgprs.t_row),
                    )
                    context.v_mul_lo_u32(
                        Vgpr(vgprs.gl_offset_d[j][i]),
                        Vgpr(vgprs.gl_offset_d[j][i]),
                        datatype_size(config.cd_type),
                    )

        context.label(lbl("gw"))
        with alloc_tmp_sgpr(1) as stmp:
            context.s_and_b32(stmp, Sgpr(sgprs.beta), 0x7FFFFFFF)
            context.s_cmp_eq_u32(stmp, 0)
            context.s_cbranch_scc1(lbl("gw_naive_beta_zero"))

        # Path for beta != 0
        for j, col in enumerate(agprs.arpgs):
            for i, row in enumerate(col):
                context.comment(f"gw_{i}_{j}")
                skip_lbl = lbl(f"skip_gw_{i}_{j}")
                needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
                needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
                needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                if needs_boundary_check_m:
                    with alloc_tmp_sgpr(1) as stmp:
                        context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                        context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                        context.s_cbranch_scc1(skip_lbl)
                if needs_boundary_check_n:
                    with alloc_tmp_sgpr(1) as stmp:
                        vwb = config.vwb
                        col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                        context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                        context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                        context.s_cbranch_scc1(skip_lbl)

                for r in range(agprs.num_reg_per_thread):
                    context.v_accvgpr_read_b32(
                        Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(row + r)
                    )
                
                cd_dwords = (agprs.num_reg_contiguous * datatype_size(config.cd_type)) // 4
                for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                    context.buffer_load_inst(cd_dwords)(
                        VgprRange(vgprs.valu_c[j][i] + l, cd_dwords),
                        Vgpr(vgprs.gl_offset_c[j][i]),
                        SgprRange(sgprs.srd_c, 4),
                        Sgpr(gl_offset_c),
                        0,
                    )

                    if agprs.num_reg_per_thread // agprs.num_reg_contiguous > 1:
                        with alloc_tmp_sgpr(1) as stmp:
                            if config.direct_to_vgpr_a and not config.trans_a:
                                increments = config.wave_tiling[0]
                            else:
                                increments = config.wavefront_size//config.mfma[1]*agprs.num_reg_contiguous
                            context.s_mul_i32(stmp, Sgpr(sgprs.stride_c_0), increments)
                            context.s_mul_i32(stmp, stmp, datatype_size(config.cd_type))
                            context.v_add_u32(Vgpr(vgprs.gl_offset_c[j][i]), Vgpr(vgprs.gl_offset_c[j][i]), stmp)
                _emit_acc_scale(
                    context,
                    [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                    config.a_type,
                    config.cd_type,
                    Sgpr(sgprs.alpha),
                )
                context.s_waitcnt(vmcnt=0)
                _emit_unpack_c(context, vgprs.valu_c[j][i], agprs.num_reg_per_thread, config.cd_type)
                for r in range(agprs.num_reg_per_thread):
                    if config.cd_type == DataType.INT32:
                        context.v_add_i32(
                            Vgpr(vgprs.valu_acc[j][i] + r),
                            Vgpr(vgprs.valu_c[j][i] + r),
                            Vgpr(vgprs.valu_acc[j][i] + r),
                        )
                    else:
                        context.v_fma_f32(
                            Vgpr(vgprs.valu_acc[j][i] + r),
                            Sgpr(sgprs.beta),
                            Vgpr(vgprs.valu_c[j][i] + r),
                            Vgpr(vgprs.valu_acc[j][i] + r),
                        )
                _emit_activation(
                    context,
                    [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                    config.activation,
                    [Vgpr(vgprs.valu_d[0][0] + k) for k in range(min(4, agprs.num_reg_per_thread))],
                )
                _emit_pack_d(context, vgprs.valu_acc[j][i], agprs.num_reg_per_thread, config.cd_type, Vgpr(vgprs.valu_d[0][0]), alloc_tmp_sgpr)

                use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4
                for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                    context.buffer_store_inst(cd_dwords, nt=use_nt)(
                        VgprRange(vgprs.valu_acc[j][i] + l, cd_dwords),
                        Vgpr(vgprs.gl_offset_d[j][i]),
                        SgprRange(sgprs.srd_d, 4),
                        Sgpr(gw_offset_d),
                        0,
                    )

                    if agprs.num_reg_per_thread // agprs.num_reg_contiguous > 1:
                        with alloc_tmp_sgpr(1) as stmp:
                            if config.direct_to_vgpr_a and not config.trans_a:
                                increments = config.wave_tiling[0]
                            else:
                                increments = config.wavefront_size//config.mfma[1]*agprs.num_reg_contiguous
                            context.s_mul_i32(stmp, Sgpr(sgprs.stride_d_0), increments)
                            context.s_mul_i32(stmp, stmp, datatype_size(config.cd_type))
                            context.v_add_u32(Vgpr(vgprs.gl_offset_d[j][i]), Vgpr(vgprs.gl_offset_d[j][i]), stmp)

                if needs_boundary_check:
                    context.label(skip_lbl)

        context.s_branch(lbl("gw_naive_end"))

        # Path for beta == 0 (Fast streaming store path)
        context.label(lbl("gw_naive_beta_zero"))
        for j, col in enumerate(agprs.arpgs):
            for i, row in enumerate(col):
                context.comment(f"gw_naive_zero_{i}_{j}")
                skip_lbl = lbl(f"skip_gw_naive_zero_{i}_{j}")
                needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
                needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
                needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                if needs_boundary_check_m:
                    with alloc_tmp_sgpr(1) as stmp:
                        context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                        context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                        context.s_cbranch_scc1(skip_lbl)
                if needs_boundary_check_n:
                    with alloc_tmp_sgpr(1) as stmp:
                        vwb = config.vwb
                        col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                        context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                        context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                        context.s_cbranch_scc1(skip_lbl)

                for r in range(agprs.num_reg_per_thread):
                    context.v_accvgpr_read_b32(
                        Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(row + r)
                    )

                _emit_acc_scale(
                    context,
                    [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                    config.a_type,
                    config.cd_type,
                    Sgpr(sgprs.alpha),
                )
                _emit_activation(
                    context,
                    [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                    config.activation,
                    [Vgpr(vgprs.valu_d[0][0] + k) for k in range(min(4, agprs.num_reg_per_thread))],
                )
                _emit_pack_d(context, vgprs.valu_acc[j][i], agprs.num_reg_per_thread, config.cd_type, Vgpr(vgprs.valu_d[0][0]), alloc_tmp_sgpr)

                cd_dwords = (agprs.num_reg_contiguous * datatype_size(config.cd_type)) // 4
                use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4
                for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                    context.buffer_store_inst(cd_dwords, nt=use_nt)(
                        VgprRange(vgprs.valu_acc[j][i] + l, cd_dwords),
                        Vgpr(vgprs.gl_offset_d[j][i]),
                        SgprRange(sgprs.srd_d, 4),
                        Sgpr(gw_offset_d),
                        0,
                    )

                    if agprs.num_reg_per_thread // agprs.num_reg_contiguous > 1:
                        with alloc_tmp_sgpr(1) as stmp:
                            if config.direct_to_vgpr_a and not config.trans_a:
                                increments = config.wave_tiling[0]
                            else:
                                increments = config.wavefront_size//config.mfma[1]*agprs.num_reg_contiguous
                            context.s_mul_i32(stmp, Sgpr(sgprs.stride_d_0), increments)
                            context.s_mul_i32(stmp, stmp, datatype_size(config.cd_type))
                            context.v_add_u32(Vgpr(vgprs.gl_offset_d[j][i]), Vgpr(vgprs.gl_offset_d[j][i]), stmp)

                if needs_boundary_check:
                    context.label(skip_lbl)

        context.label(lbl("gw_naive_end"))
        context.s_waitcnt(vmcnt=0)

    def gw_vgpr_minimized():
        vwb = config.vwb
        # 1. Compute base t_col and base t_row at (i=0, j=0)
        context.v_and_b32(
            Vgpr(vgprs.t_col), config.mfma[1] - 1, Vgpr(vgprs.wt_id)
        )
        if vwb > 1:
            context.v_lshlrev_b32(
                Vgpr(vgprs.t_col), int(math.log2(vwb)), Vgpr(vgprs.t_col)
            )
        context.v_add_i32(
            Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), Vgpr(vgprs.w_col)
        )

        context.v_lshrrev_b32(
            Vgpr(vgprs.t_row),
            int(math.log2(config.mfma[1])),
            Vgpr(vgprs.wt_id),
        )
        if config.direct_to_vgpr_a and not config.trans_a:
            W = config.wave_tiling[0]
            context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4 * W, Vgpr(vgprs.t_row))
            vtmp = Vgpr(vgprs.valu_c[0][0])
            context.v_mul_lo_u32(vtmp, W, Vgpr(vgprs.w_row))
            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
        elif config.direct_to_vgpr_a:
            context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
            vtmp = Vgpr(vgprs.valu_c[0][0])
            context.v_mul_lo_u32(vtmp, config.wave_tiling[0], Vgpr(vgprs.w_row))
            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
        else:
            context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
            context.v_add_i32(
                Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.w_row)
            )

        # 2. Compute base voffset for D
        base_voffset_d = vgprs.gl_offset_d[0][0]
        context.v_mul_lo_u32(
            Vgpr(base_voffset_d),
            Vgpr(vgprs.t_col),
            Sgpr(sgprs.stride_d_1),
        )
        context.v_add_u32(
            Vgpr(base_voffset_d),
            Vgpr(base_voffset_d),
            Vgpr(vgprs.t_row),
        )
        context.v_mul_lo_u32(
            Vgpr(base_voffset_d),
            Vgpr(base_voffset_d),
            datatype_size(config.cd_type),
        )

        # Row step (in bytes) between consecutive row tiles i:
        if config.direct_to_vgpr_a and not config.trans_a:
            row_elem_step = 1
        elif config.direct_to_vgpr_a:
            row_elem_step = config.mfma[0]
        else:
            row_elem_step = config.wave_group[0] * config.mfma[0]
        row_step_bytes = row_elem_step * datatype_size(config.cd_type)

        # Intra-tile chunk step (in bytes) if num_reg_per_thread > num_reg_contiguous:
        if config.direct_to_vgpr_a and not config.trans_a:
            chunk_increments = config.wave_tiling[0]
        else:
            chunk_increments = (config.wavefront_size // config.mfma[1]) * agprs.num_reg_contiguous
        chunk_step_bytes = chunk_increments * datatype_size(config.cd_type)

        col_step_elem = config.wave_group[1] * config.mfma[1]

        # 3. Check beta == 0
        with alloc_tmp_sgpr(1) as stmp:
            context.s_and_b32(stmp, Sgpr(sgprs.beta), 0x7FFFFFFF)
            context.s_cmp_eq_u32(stmp, 0)
            context.s_cbranch_scc1(lbl("gw_min_beta_zero"))

        # ----------------------------------------------------
        # Path for beta != 0
        # ----------------------------------------------------
        base_voffset_c = vgprs.gl_offset_c[0][0]
        context.v_mul_lo_u32(
            Vgpr(base_voffset_c),
            Vgpr(vgprs.t_col),
            Sgpr(sgprs.stride_c_1),
        )
        context.v_add_u32(
            Vgpr(base_voffset_c),
            Vgpr(base_voffset_c),
            Vgpr(vgprs.t_row),
        )
        context.v_mul_lo_u32(
            Vgpr(base_voffset_c),
            Vgpr(base_voffset_c),
            datatype_size(config.cd_type),
        )

        with alloc_tmp_sgpr(4 if vwb > 1 else 2) as srange_cols:
            if vwb > 1:
                stmp_col_d, stmp_col_c, stmp_col_d_jump, stmp_col_c_jump = srange_cols.split()
                jump_elem = vwb * col_step_elem - (vwb - 1)
                context.s_mul_i32(stmp_col_d, Sgpr(sgprs.stride_d_1), datatype_size(config.cd_type))
                context.s_mul_i32(stmp_col_c, Sgpr(sgprs.stride_c_1), datatype_size(config.cd_type))
                context.s_mul_i32(stmp_col_d_jump, Sgpr(sgprs.stride_d_1), jump_elem * datatype_size(config.cd_type))
                context.s_mul_i32(stmp_col_c_jump, Sgpr(sgprs.stride_c_1), jump_elem * datatype_size(config.cd_type))
            else:
                stmp_col_d, stmp_col_c = srange_cols.split()
                context.s_mul_i32(
                    stmp_col_d,
                    Sgpr(sgprs.stride_d_1),
                    col_step_elem * datatype_size(config.cd_type),
                )
                context.s_mul_i32(
                    stmp_col_c,
                    Sgpr(sgprs.stride_c_1),
                    col_step_elem * datatype_size(config.cd_type),
                )

            for j in range(len(vgprs.gl_offset_d)):
                for i in range(len(vgprs.gl_offset_d[j])):
                    skip_lbl = lbl(f"skip_gw_min_{i}_{j}")
                    needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
                    needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
                    needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                    if needs_boundary_check_m:
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                            context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                            context.s_cbranch_scc1(skip_lbl)
                    if needs_boundary_check_n:
                        with alloc_tmp_sgpr(1) as stmp:
                            col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                            context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                            context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                            context.s_cbranch_scc1(skip_lbl)

                    for r in range(agprs.num_reg_per_thread):
                        context.v_accvgpr_read_b32(
                            Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(agprs.arpgs[j][i] + r)
                        )

                    cd_dwords = (agprs.num_reg_contiguous * datatype_size(config.cd_type)) // 4
                    for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                        c_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                        context.buffer_load_inst(cd_dwords)(
                            VgprRange(vgprs.valu_c[j][i] + l, cd_dwords),
                            Vgpr(base_voffset_c),
                            SgprRange(sgprs.srd_c, 4),
                            Sgpr(gl_offset_c),
                            c_offset,
                        )

                    _emit_acc_scale(
                        context,
                        [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                        config.a_type,
                        config.cd_type,
                        Sgpr(sgprs.alpha),
                    )
                    context.s_waitcnt(vmcnt=0)
                    _emit_unpack_c(context, vgprs.valu_c[j][i], agprs.num_reg_per_thread, config.cd_type)
                    for r in range(agprs.num_reg_per_thread):
                        if config.cd_type == DataType.INT32:
                            context.v_add_i32(
                                Vgpr(vgprs.valu_acc[j][i] + r),
                                Vgpr(vgprs.valu_c[j][i] + r),
                                Vgpr(vgprs.valu_acc[j][i] + r),
                            )
                        else:
                            context.v_fma_f32(
                                Vgpr(vgprs.valu_acc[j][i] + r),
                                Sgpr(sgprs.beta),
                                Vgpr(vgprs.valu_c[j][i] + r),
                                Vgpr(vgprs.valu_acc[j][i] + r),
                            )
                    _emit_activation(
                        context,
                        [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                        config.activation,
                        [Vgpr(vgprs.valu_d[0][0] + k) for k in range(min(4, agprs.num_reg_per_thread))],
                    )
                    _emit_pack_d(context, vgprs.valu_acc[j][i], agprs.num_reg_per_thread, config.cd_type, Vgpr(vgprs.valu_d[0][0]), alloc_tmp_sgpr)

                    use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4
                    for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                        d_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                        context.buffer_store_inst(cd_dwords, nt=use_nt)(
                            VgprRange(vgprs.valu_acc[j][i] + l, cd_dwords),
                            Vgpr(base_voffset_d),
                            SgprRange(sgprs.srd_d, 4),
                            Sgpr(gw_offset_d),
                            d_offset,
                        )

                    if needs_boundary_check:
                        context.label(skip_lbl)

                if j < len(vgprs.gl_offset_d) - 1:
                    if vwb > 1 and (j + 1) % vwb == 0:
                        context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d_jump)
                        context.s_add_i32(Sgpr(gl_offset_c), Sgpr(gl_offset_c), stmp_col_c_jump)
                    else:
                        context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d)
                        context.s_add_i32(Sgpr(gl_offset_c), Sgpr(gl_offset_c), stmp_col_c)

        context.s_branch(lbl("gw_min_end"))

        # ----------------------------------------------------
        # Path for beta == 0 (Fast streaming store path)
        # ----------------------------------------------------
        context.label(lbl("gw_min_beta_zero"))
        with alloc_tmp_sgpr(2 if vwb > 1 else 1) as srange_cols_zero:
            if vwb > 1:
                stmp_col_d, stmp_col_d_jump = srange_cols_zero.split()
                jump_elem = vwb * col_step_elem - (vwb - 1)
                context.s_mul_i32(stmp_col_d, Sgpr(sgprs.stride_d_1), datatype_size(config.cd_type))
                context.s_mul_i32(stmp_col_d_jump, Sgpr(sgprs.stride_d_1), jump_elem * datatype_size(config.cd_type))
            else:
                stmp_col_d = srange_cols_zero
                context.s_mul_i32(
                    stmp_col_d,
                    Sgpr(sgprs.stride_d_1),
                    col_step_elem * datatype_size(config.cd_type),
                )

            wt0 = len(vgprs.gl_offset_d[0])
            epilogue_pool_base = (vgprs.valu_acc[0][0] + agprs.num_reg_per_thread + 3) // 4 * 4
            avail_epilogue_bufs = max(0, (context.max_vgpr - epilogue_pool_base) // agprs.num_reg_per_thread)
            needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
            needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
            use_pipelined_epilogue = (not needs_boundary_check_m) and (avail_epilogue_bufs >= 2 * wt0)
            use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4

            for j in range(len(vgprs.gl_offset_d)):
                if use_pipelined_epilogue:
                    skip_col_lbl = lbl(f"skip_gw_min_zero_col_{j}")
                    if needs_boundary_check_n:
                        with alloc_tmp_sgpr(1) as stmp:
                            col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                            context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                            context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                            context.s_cbranch_scc1(skip_col_lbl)

                    col_buf_base = epilogue_pool_base + (j % 2) * wt0 * agprs.num_reg_per_thread
                    for i in range(wt0):
                        for r in range(agprs.num_reg_per_thread):
                            context.v_accvgpr_read_b32(
                                Vgpr(col_buf_base + i * agprs.num_reg_per_thread + r),
                                AccVgpr(agprs.arpgs[j][i] + r),
                            )
                    _emit_acc_scale(
                        context,
                        [
                            Vgpr(col_buf_base + i * agprs.num_reg_per_thread + r)
                            for i in range(wt0)
                            for r in range(agprs.num_reg_per_thread)
                        ],
                        config.a_type,
                        config.cd_type,
                        Sgpr(sgprs.alpha),
                    )
                    _emit_activation(
                        context,
                        [
                            Vgpr(col_buf_base + i * agprs.num_reg_per_thread + r)
                            for i in range(wt0)
                            for r in range(agprs.num_reg_per_thread)
                        ],
                        config.activation,
                        [Vgpr(vgprs.valu_d[0][0] + k) for k in range(min(4, agprs.num_reg_per_thread))],
                    )
                    cd_dwords = (agprs.num_reg_contiguous * datatype_size(config.cd_type)) // 4
                    for i in range(wt0):
                        _emit_pack_d(
                            context,
                            col_buf_base + i * agprs.num_reg_per_thread,
                            agprs.num_reg_per_thread,
                            config.cd_type,
                            Vgpr(vgprs.valu_d[0][0]),
                            alloc_tmp_sgpr,
                        )
                        for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                            d_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                            context.buffer_store_inst(cd_dwords, nt=use_nt)(
                                VgprRange(col_buf_base + i * agprs.num_reg_per_thread + l, cd_dwords),
                                Vgpr(base_voffset_d),
                                SgprRange(sgprs.srd_d, 4),
                                Sgpr(gw_offset_d),
                                d_offset,
                            )
                    if needs_boundary_check_n:
                        context.label(skip_col_lbl)
                else:
                    for i in range(len(vgprs.gl_offset_d[j])):
                        skip_lbl = lbl(f"skip_gw_min_zero_{i}_{j}")
                        needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                        if needs_boundary_check_m:
                            with alloc_tmp_sgpr(1) as stmp:
                                context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                                context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                                context.s_cbranch_scc1(skip_lbl)
                        if needs_boundary_check_n:
                            with alloc_tmp_sgpr(1) as stmp:
                                col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                                context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                                context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                                context.s_cbranch_scc1(skip_lbl)

                        for r in range(agprs.num_reg_per_thread):
                            context.v_accvgpr_read_b32(
                                Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(agprs.arpgs[j][i] + r)
                            )

                        _emit_acc_scale(
                            context,
                            [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                            config.a_type,
                            config.cd_type,
                            Sgpr(sgprs.alpha),
                        )
                        _emit_activation(
                            context,
                            [Vgpr(vgprs.valu_acc[j][i] + r) for r in range(agprs.num_reg_per_thread)],
                            config.activation,
                            [Vgpr(vgprs.valu_d[0][0] + k) for k in range(min(4, agprs.num_reg_per_thread))],
                        )
                        _emit_pack_d(context, vgprs.valu_acc[j][i], agprs.num_reg_per_thread, config.cd_type, Vgpr(vgprs.valu_d[0][0]), alloc_tmp_sgpr)

                        cd_dwords = (agprs.num_reg_contiguous * datatype_size(config.cd_type)) // 4
                        for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                            d_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                            context.buffer_store_inst(cd_dwords, nt=use_nt)(
                                VgprRange(vgprs.valu_acc[j][i] + l, cd_dwords),
                                Vgpr(base_voffset_d),
                                SgprRange(sgprs.srd_d, 4),
                                Sgpr(gw_offset_d),
                                d_offset,
                            )

                        if needs_boundary_check:
                            context.label(skip_lbl)

                if j < len(vgprs.gl_offset_d) - 1:
                    if vwb > 1 and (j + 1) % vwb == 0:
                        context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d_jump)
                    else:
                        context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d)

        context.label(lbl("gw_min_end"))
        context.s_waitcnt(vmcnt=0)
    if opt.gw == 0:
        gw_naive()
    else:
        gw_vgpr_minimized()

    _emit_epilogue_exit(context, sgprs, alloc_tmp_sgpr, lbl, has_sk, "epilogue_norm")
