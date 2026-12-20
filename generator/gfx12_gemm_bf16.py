"""Cooperative Wave32 BF16 TN matrix multiply."""

from __future__ import annotations
from typing import TYPE_CHECKING

from generator.isa import FunctionMeta, GpuContext, Sgpr, SgprRange, Vgpr, VgprRange, WorkgroupId

if TYPE_CHECKING:
    from generator.gfx12_gemm import Gfx12Gemm


def emit_cooperative_bf16(
    ctx: GpuContext, meta: FunctionMeta, kernel: Gfx12Gemm, tile: tuple[int, int, int],
    *, fp8: bool = False,
) -> None:
    bm, bn, depth = tile
    wave_rows = meta.workgroup_size // 64
    wave_m, wave_n = bm // (16 * wave_rows), bn // 32
    element_bytes = 1 if fp8 else 2
    fragment_words = 2 * element_bytes
    lds_pitch = depth * element_bytes + 16
    read = ctx.ds_load_b64 if fp8 else ctx.ds_load_b128
    mma = ctx.v_wmma_f32_16x16x16_fp8_fp8 if fp8 else ctx.v_wmma_f32_16x16x16_bf16
    slot_bytes = (bm + bn) * lds_pitch
    slots = (0,) if kernel.single_lds else (0, slot_bytes)
    meta.group_segment_fixed_size = len(slots) * slot_bytes

    kernarg = SgprRange(0, 2)
    a_ptr, b_ptr, d_ptr = (SgprRange(i, 2) for i in (8, 10, 12))
    base_m, base_n, step = Sgpr(2), Sgpr(3), Sgpr(4)
    rows_left = Sgpr(20)
    prefix = kernel.name
    ctx.s_load_b128(SgprRange(8, 4), kernarg)
    ctx.s_load_b128(SgprRange(12, 4), kernarg, 16)
    if fp8:
        ctx.s_load_b32(rows_left, kernarg, 40)
    ctx.s_mov_b32(base_m, WorkgroupId.Y)
    ctx.s_mov_b32(base_n, WorkgroupId.X)
    if (fp8 and kernel.fp8_group_m == 4) or (not fp8 and kernel.single_lds and kernel.m == 2048):
        # Visit four M tiles per N tile to reuse the corresponding B rows.
        group_m = 4
        low, linear = Sgpr(5), Sgpr(6)
        if fp8:
            # The permutation is bijective only for complete groups of grid rows.
            ctx.s_and_b32(low, base_m, -group_m)
            ctx.s_add_i32(low, low, group_m - 1)
            ctx.s_mul_i32(low, low, bm)
            ctx.s_wait_kmcnt(0)
            ctx.s_cmp_lt_u32(low, rows_left)
            ctx.s_cbranch_scc0(f"{prefix}_grid_ready")
        ctx.s_and_b32(low, base_m, group_m - 1)
        ctx.s_mul_i32(linear, low, kernel.n // bn)
        ctx.s_add_i32(linear, linear, base_n)
        ctx.s_and_b32(base_m, base_m, -group_m)
        ctx.s_and_b32(low, linear, group_m - 1)
        ctx.s_add_i32(base_m, base_m, low)
        ctx.s_lshr_b32(base_n, linear, group_m.bit_length() - 1)
        if fp8:
            ctx.label(f"{prefix}_grid_ready")
    ctx.s_mul_i32(base_m, base_m, bm)
    ctx.s_mul_i32(base_n, base_n, bn)
    if fp8:
        if kernel.fp8_group_m == 1:
            ctx.s_wait_kmcnt(0)
        ctx.s_sub_i32(rows_left, rows_left, base_m)

    next_vgpr = 1

    def reserve(size=1):
        nonlocal next_vgpr
        start = next_vgpr
        next_vgpr += size
        return Vgpr(start) if size == 1 else VgprRange(start, size)

    tid = Vgpr(0)
    load_row, chunk = reserve(), reserve()
    a_global, b_global, lds_write = reserve(), reserve(), reserve()
    temp = reserve()
    col, group, a_row, b_row = (reserve() for _ in range(4))
    a_lds, b_lds, out = reserve(), reserve(), reserve()
    chunks_per_row = depth * element_bytes // 16
    copy_rows = meta.workgroup_size // chunks_per_row
    staging_start = next_vgpr
    prefetch_a = [reserve(4) for _ in range(bm // copy_rows)]
    prefetch_b = [reserve(4) for _ in range(bn // copy_rows)]
    operands = [
        ([reserve(fragment_words) for _ in range(wave_m)],
         [reserve(fragment_words) for _ in range(wave_n)])
        for _ in range(2)
    ]
    accumulator = [[reserve(8) for _ in range(wave_n)] for _ in range(wave_m)]

    ctx.v_lshrrev_b32(load_row, chunks_per_row.bit_length() - 1, tid)
    ctx.v_and_b32(chunk, chunks_per_row - 1, tid)
    ctx.v_lshlrev_b32(temp, 4, chunk)
    for addr, base in ((a_global, base_m), (b_global, base_n)):
        ctx.v_add_u32(addr, base, load_row)
        ctx.v_mul_lo_u32(addr, addr, kernel.k * element_bytes)
        ctx.v_add_u32(addr, temp, addr)

    # A global vector covers K = [0:8] or [8:16] within a WMMA slice.
    # Place its two halves in the groups for {0:4, 8:12} and {4:8, 12:16}
    # so a wave can fetch each complete fragment with one LDS b128 load.
    if fp8:
        ctx.v_lshlrev_b32(chunk, 4, chunk)
    else:
        ctx.v_and_b32(temp, 1, chunk)
        ctx.v_lshlrev_b32(temp, 3, temp)
        ctx.v_and_b32(chunk, chunks_per_row - 2, chunk)
        ctx.v_lshlrev_b32(chunk, 4, chunk)
        ctx.v_add_u32(chunk, temp, chunk)
    ctx.v_mul_lo_u32(lds_write, load_row, lds_pitch)
    ctx.v_add_u32(lds_write, chunk, lds_write)

    ctx.v_and_b32(col, 15, tid)
    ctx.v_and_b32(group, 16, tid)
    ctx.v_lshrrev_b32(group, 4, group)
    ctx.v_and_b32(a_row, (wave_rows - 1) * 64, tid)
    ctx.v_mul_lo_u32(a_row, a_row, wave_m)
    ctx.v_lshrrev_b32(a_row, 2, a_row)
    ctx.v_and_b32(b_row, 32, tid)
    ctx.v_mul_lo_u32(b_row, b_row, wave_n)
    ctx.v_lshrrev_b32(b_row, 1, b_row)
    ctx.v_add_u32(a_lds, col, a_row)
    ctx.v_add_u32(b_lds, col, b_row)
    ctx.v_lshlrev_b32(temp, 3 if fp8 else 4, group)
    for addr in (a_lds, b_lds):
        ctx.v_mul_lo_u32(addr, addr, lds_pitch)
        ctx.v_add_u32(addr, temp, addr)

    for tile_row in accumulator:
        for fragment in tile_row:
            for value in fragment.split():
                ctx.v_mov_b32(value, 0)

    def prefetch(suffix):
        done = f"{prefix}_loaded_a_{suffix}"
        if fp8:
            tail = f"{prefix}_tail_a_{suffix}"
            ctx.s_cmp_lt_u32(rows_left, bm)
            ctx.s_cbranch_scc1(tail)
        for i, fragment in enumerate(prefetch_a):
            ctx.global_load_b128(fragment, a_global, i * copy_rows * kernel.k * element_bytes, a_ptr)
        if fp8:
            ctx.s_branch(done)
            ctx.label(tail)
            for i, fragment in enumerate(prefetch_a):
                for value in fragment.split():
                    ctx.v_mov_b32(value, 0)
                ctx.v_add_u32(temp, i * copy_rows, load_row)
                ctx.v_cmpx_gt_u32(rows_left, temp)
                ctx.global_load_b128(fragment, a_global, i * copy_rows * kernel.k, a_ptr)
                ctx.restore_wave32_exec()
            ctx.label(done)
        for i, fragment in enumerate(prefetch_b):
            ctx.global_load_b128(fragment, b_global, i * copy_rows * kernel.k * element_bytes, b_ptr)

    def publish(slot):
        ctx.s_wait_loadcnt(0)
        for base, copies in ((slot, prefetch_a), (slot + bm * lds_pitch, prefetch_b)):
            for i, fragment in enumerate(copies):
                offset = base + i * copy_rows * lds_pitch
                if fp8:
                    _, second, third, _ = fragment.split()
                    ctx.v_swap_b32(second, third)
                    ctx.ds_store_b128(lds_write, fragment, offset)
                else:
                    lo, hi = fragment.split(2)
                    ctx.ds_store_b64(lds_write, lo, offset)
                    ctx.ds_store_b64(lds_write, hi, offset + 16)
        ctx.s_wait_dscnt(0)
        ctx.s_barrier_signal()
        ctx.s_barrier_wait()

    def load_operands(slice_index, slot):
        a, b = operands[slice_index % 2]
        for addr, base, fragments in ((a_lds, slot, a), (b_lds, slot + bm * lds_pitch, b)):
            for i, fragment in enumerate(fragments):
                read(fragment, addr, base + (slice_index * element_bytes + i * lds_pitch) * 16)

    def multiply(slot, reuse_slot=False):
        load_operands(0, slot)
        for k_slice in range(depth // 16):
            pending = 0
            if k_slice + 1 < depth // 16:
                load_operands(k_slice + 1, slot)
                pending = wave_m + wave_n
            ctx.s_wait_dscnt(pending)
            if reuse_slot and pending == 0:
                # Signal after the last LDS read. Finish WMMA while the
                # other waves complete their reads of the shared tile.
                ctx.s_barrier_signal()
            a, b = operands[k_slice % 2]
            for i, a_frag in enumerate(a):
                for j, b_frag in enumerate(b):
                    acc = accumulator[i][j]
                    mma(acc, a_frag, b_frag, acc)
        if reuse_slot:
            ctx.s_barrier_wait()

    ctx.s_wait_kmcnt(0)
    prefetch("first")
    publish(0)
    ctx.s_mov_b32(step, 1)
    ctx.label(f"{prefix}_loop")
    for slot in slots:
        ctx.s_cmp_lt_u32(step, kernel.k // depth)
        ctx.s_cbranch_scc0(f"{prefix}_final_{slot}")
        ctx.v_add_u32(a_global, depth * element_bytes, a_global)
        ctx.v_add_u32(b_global, depth * element_bytes, b_global)
        prefetch(slot)
        multiply(slot, reuse_slot=kernel.single_lds)
        publish(slot if kernel.single_lds else slot_bytes - slot)
        ctx.s_add_i32(step, step, 1)
    ctx.s_branch(f"{prefix}_loop")

    for slot in slots:
        ctx.label(f"{prefix}_final_{slot}")
        multiply(slot)
        if slot != slots[-1]:
            ctx.s_branch(f"{prefix}_epilogue")
    ctx.label(f"{prefix}_epilogue")
    ctx.v_lshlrev_b32(temp, 3, group)
    ctx.v_add_u32(a_row, temp, a_row)
    if fp8:
        ctx.v_mov_b32(load_row, a_row)
    ctx.v_add_u32(a_row, base_m, a_row)
    ctx.v_add_u32(b_row, base_n, b_row)
    ctx.v_add_u32(b_row, col, b_row)
    if fp8:
        from generator.gfx12_gemm_fp8 import emit_fp8_epilogue

        next_vgpr = staging_start
        emit_fp8_epilogue(ctx, kernel, reserve, accumulator, a_row, b_row, out, d_ptr,
                         rows_left, load_row)
        return
    ctx.v_lshlrev_b32(b_row, 2, b_row)
    ctx.v_mul_lo_u32(out, a_row, kernel.n * 4)
    ctx.v_add_u32(out, b_row, out)
    for i, tile_row in enumerate(accumulator):
        for j, fragment in enumerate(tile_row):
            for r, value in enumerate(fragment.split()):
                ctx.global_store_b32(out, value, (i * 16 + r) * kernel.n * 4 + j * 64, d_ptr)
    ctx.s_wait_storecnt(0)
    ctx.s_endpgm()
