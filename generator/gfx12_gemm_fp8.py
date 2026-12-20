"""Cooperative OCP E4M3 TN lowering and FP32/BF16 epilogues."""

from generator.gfx12_gemm_bf16 import emit_cooperative_bf16
from generator.isa import SgprRange


def emit_cooperative_fp8(ctx, meta, kernel, tile):
    emit_cooperative_bf16(ctx, meta, kernel, tile, fp8=True)


def round_bf16(ctx, value, scratch):
    ctx.v_lshrrev_b32(scratch, 16, value)
    ctx.v_and_b32(scratch, 1, scratch)
    ctx.v_add_u32(scratch, 0x7FFF, scratch)
    ctx.v_add_u32(value, scratch, value)
    ctx.v_lshrrev_b32(value, 16, value)


def emit_fp8_epilogue(ctx, kernel, reserve, accum, row, col, out, d_ptr, rows_left, local_row):
    a_ptr, b_ptr = SgprRange(14, 2), SgprRange(16, 2)
    size = 2 if kernel.out_dtype == "bf16" else 4
    store = ctx.global_store_b16 if size == 2 else ctx.global_store_b32
    if kernel.scale != "none":
        ctx.s_load_b128(SgprRange(12, 4), SgprRange(0, 2), 16)
        ctx.s_load_b128(SgprRange(16, 4), SgprRange(0, 2), 32)
    scratch, zero = reserve(), reserve()
    ctx.v_mul_lo_u32(out, row, kernel.n * size)
    ctx.v_lshlrev_b32(scratch, 1 if size == 2 else 2, col)
    ctx.v_add_u32(out, scratch, out)
    if kernel.scale != "none":
        ctx.v_mov_b32(zero, 0)
        ctx.s_wait_kmcnt(0)
        sa, sb = reserve(), reserve()
        if not kernel.row_scale:
            ctx.global_load_b32(sa, zero, sbase=a_ptr)
        if not kernel.channel_scale:
            ctx.global_load_b32(sb, zero, sbase=b_ptr)
        ctx.v_lshlrev_b32(row, 2, row)
        ctx.v_lshlrev_b32(col, 2, col)
        b_scales = [reserve() for _ in accum[0]] if kernel.channel_scale else [sb] * len(accum[0])
        if kernel.channel_scale:
            for j, value in enumerate(b_scales):
                ctx.global_load_b32(value, col, j * 64, b_ptr)
        ctx.s_wait_loadcnt(0)

    tail_label = f"{kernel.name}_tail_epilogue"
    ctx.s_cmp_lt_u32(rows_left, kernel.block_m)
    ctx.s_cbranch_scc1(tail_label)
    a_fragments = [reserve(4) for _ in range(2)] if kernel.row_scale else []
    a_scales = [reg for fragment in a_fragments for reg in fragment.split()]
    # Full tiles keep the vector scale loads. At the edge, each scale and
    # output row gets its own predicate because the boundary can split a vector.
    for tail in (False, True):
        if tail:
            ctx.label(tail_label)
        for i, tiles in enumerate(accum):
            if kernel.row_scale:
                if tail:
                    for r, reg in enumerate(a_scales):
                        ctx.v_add_u32(scratch, i * 16 + r, local_row)
                        ctx.v_cmpx_gt_u32(rows_left, scratch)
                        ctx.global_load_b32(reg, row, (i * 16 + r) * 4, a_ptr)
                        ctx.restore_wave32_exec()
                else:
                    for fragment, start in zip(a_fragments, (0, 4)):
                        ctx.global_load_b128(fragment, row, (i * 16 + start) * 4, a_ptr)
                ctx.s_wait_loadcnt(0)

            values = [fragment.split() for fragment in tiles]
            for r in range(8):
                for j, fragment in enumerate(values):
                    value = fragment[r]
                    if kernel.scale != "none":
                        ctx.v_mul_f32(value, a_scales[r] if a_scales else sa, value)
                        ctx.v_mul_f32(value, b_scales[j], value)
                    if size == 2:
                        round_bf16(ctx, value, scratch)
                if tail:
                    ctx.v_add_u32(scratch, i * 16 + r, local_row)
                    ctx.v_cmpx_gt_u32(rows_left, scratch)
                for j, fragment in enumerate(values):
                    store(out, fragment[r], ((i * 16 + r) * kernel.n + j * 16) * size, d_ptr)
                if tail:
                    ctx.restore_wave32_exec()
        ctx.s_endpgm()
