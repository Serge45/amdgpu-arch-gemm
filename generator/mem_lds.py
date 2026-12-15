from __future__ import annotations
from typing import Optional
import math

from generator.isa import (
    Sgpr,
    SgprRange,
    Vgpr,
    VgprRange,
)
from generator.config import datatype_size

class LdsOpsMixin:
    """LDS Write/Read, address swap, and LW/LR address setup methods for MemoryOps."""

    def make_lw_a_write(self, row, vdata):
        return lambda: self.context.ds_write_inst(self.config.num_bytes_per_buffer_load[0])(
            Vgpr(row), vdata, self.config.lds_offset_bytes[0]
        )

    def make_lw_b_write(self, row, vdata, const_offset=0):
        return lambda: self.context.ds_write_inst(self.config.num_bytes_per_buffer_load[1])(
            Vgpr(row), vdata, self.config.lds_offset_bytes[1] + const_offset
        )

    def make_lw_b_write_b32(self, row, vdata_single, const_offset=0):
        return lambda: self.context.ds_write_b32(
            Vgpr(row), vdata_single, self.config.lds_offset_bytes[1] + const_offset
        )

    def make_lw_b_write_b64(self, row, vdata_pair, const_offset=0):
        return lambda: self.context.ds_write_b64(
            Vgpr(row), vdata_pair, self.config.lds_offset_bytes[1] + const_offset
        )

    def lw_a_gen(self, g_buf_idx: int = 0):
        config, vgprs = self.config, self.vgprs
        for j, col in enumerate(vgprs.lw_addr_a):
            for i, row in enumerate(col):
                vdata = (
                    VgprRange(
                        vgprs.gl_data_a[g_buf_idx][j][i],
                        config.num_bytes_per_buffer_load[0] // 4,
                    )
                    if config.num_bytes_per_buffer_load[0] > 4
                    else Vgpr(vgprs.gl_data_a[g_buf_idx][j][i])
                )
                yield self.make_lw_a_write(row, vdata)

    def lw_b_gen(self, g_buf_idx: int = 0, lds_buf_idx: int = 0):
        config, vgprs = self.config, self.vgprs
        for j, col in enumerate(vgprs.lw_addr_b):
            for i, row in enumerate(col):
                vdata = (
                    VgprRange(
                        vgprs.gl_data_b[g_buf_idx][j][i],
                        config.num_bytes_per_buffer_load[1] // 4,
                    )
                    if config.num_bytes_per_buffer_load[1] > 4
                    else Vgpr(vgprs.gl_data_b[g_buf_idx][j][i])
                )
                const_offset = (
                    (j * self.num_load_threads1_b * self.stride_lds_elem_b + i * self.num_load_threads0_b * self.gl_num_elements_b)
                    * datatype_size(config.b_type)
                    if config.direct_to_vgpr_a
                    else 0
                )
                if config.lds_block_size_per_pad_b > 0 and config.lds_pad_b > 0:
                    pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                    const_offset += (const_offset // config.lds_block_size_per_pad_b) * pad_bytes
                if config.direct_to_vgpr_a and not config.single_buffer_lds:
                    const_offset += lds_buf_idx * config.lds_swap_offset_bytes
                yield self.make_lw_b_write(row, vdata, const_offset)

    def make_lw_b_and_reload_write(self, row, vdata, j, i, num_dwords_per_load):
        def emit():
            self.context.ds_write_inst(self.config.num_bytes_per_buffer_load[1])(
                Vgpr(row), vdata, self.config.lds_offset_bytes[1]
            )
            self.context.buffer_load_inst(num_dwords_per_load)(
                vdata,
                Vgpr(self.vgprs.gl_offset_b[j][i]),
                SgprRange(self.sgprs.srd_b, 4),
                Sgpr(self.sgprs.gl_offset_b),
                0,
            )
        return emit

    def lw_b_and_reload_gen(self, g_buf_idx: int = 0):
        config, vgprs = self.config, self.vgprs
        for j, col in enumerate(vgprs.lw_addr_b):
            for i, row in enumerate(col):
                num_dwords_b = config.num_bytes_per_buffer_load[1] // 4
                vdata = (
                    VgprRange(vgprs.gl_data_b[g_buf_idx][j][i], num_dwords_b)
                    if num_dwords_b > 1
                    else Vgpr(vgprs.gl_data_b[g_buf_idx][j][i])
                )
                yield self.make_lw_b_and_reload_write(row, vdata, j, i, num_dwords_b)

    def lw_b_write_nodes_gen(self, g_buf_idx: int = 0, lds_buf_idx: int = 0):
        config, vgprs = self.config, self.vgprs
        group_idx = 0
        for j, col in enumerate(vgprs.lw_addr_b):
            for i, row in enumerate(col):
                vdata = (
                    VgprRange(
                        vgprs.gl_data_b[g_buf_idx][j][i],
                        config.num_bytes_per_buffer_load[1] // 4,
                    )
                    if config.num_bytes_per_buffer_load[1] > 4
                    else Vgpr(vgprs.gl_data_b[g_buf_idx][j][i])
                )
                const_offset = (
                    (j * self.num_load_threads1_b * self.stride_lds_elem_b + i * self.num_load_threads0_b * self.gl_num_elements_b)
                    * datatype_size(config.b_type)
                    if config.direct_to_vgpr_a
                    else 0
                )
                if config.lds_block_size_per_pad_b > 0 and config.lds_pad_b > 0:
                    pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                    const_offset += (const_offset // config.lds_block_size_per_pad_b) * pad_bytes
                if config.direct_to_vgpr_a and not config.single_buffer_lds:
                    const_offset += lds_buf_idx * config.lds_swap_offset_bytes
                if config.split_lds_write_b64 and config.num_bytes_per_buffer_load[1] == 16:
                    base_v = vgprs.gl_data_b[g_buf_idx][j][i]
                    for d in range(2):
                        v_pair = VgprRange(base_v + d * 2, 2)
                        yield self.make_lw_b_write_b64(row, v_pair, const_offset + d * 8), row, v_pair, group_idx, d
                elif config.split_lds_write_b32 and config.num_bytes_per_buffer_load[1] == 16:
                    base_v = vgprs.gl_data_b[g_buf_idx][j][i]
                    for d in range(4):
                        v_single = Vgpr(base_v + d)
                        yield self.make_lw_b_write_b32(row, v_single, const_offset + d * 4), row, v_single, group_idx, d
                else:
                    yield self.make_lw_b_write(row, vdata, const_offset), row, vdata, group_idx, 0
                group_idx += 1

    def reload_b_nodes_gen(self, g_buf_idx: int = 0):
        config, vgprs = self.config, self.vgprs
        group_idx = 0
        for j, col in enumerate(vgprs.lw_addr_b):
            for i, row in enumerate(col):
                num_dwords_b = config.num_bytes_per_buffer_load[1] // 4
                vdata = (
                    VgprRange(vgprs.gl_data_b[g_buf_idx][j][i], num_dwords_b)
                    if num_dwords_b > 1
                    else Vgpr(vgprs.gl_data_b[g_buf_idx][j][i])
                )
                yield self.make_gl_b_load(vdata, j, i, num_dwords_b), vdata, group_idx
                group_idx += 1

    def lw_a(self, g_buf_idx: int = 0):
        for inst in self.lw_a_gen(g_buf_idx):
            inst()

    def lw_b(self, g_buf_idx: int = 0, lds_buf_idx: int = 0):
        for inst in self.lw_b_gen(g_buf_idx, lds_buf_idx):
            inst()


    def swap_lds_write_addr(self):
        if self.config.single_buffer_lds:
            return
        context, sgprs, vgprs = self.context, self.sgprs, self.vgprs
        context.comment("swap ds write address")
        context.s_mov_b32(Sgpr(sgprs.lds_start_addr), self.config.lds_swap_offset_bytes)
        for j, col in enumerate(vgprs.lw_addr_a):
            for i, row in enumerate(col):
                context.v_add_u32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_start_addr))

        if self.config.direct_to_vgpr_a:
            context.v_add_u32(Vgpr(vgprs.lw_addr_b[0][0]), Vgpr(vgprs.lw_addr_b[0][0]), Sgpr(sgprs.lds_start_addr))
        else:
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    context.v_add_u32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_start_addr))


    def make_lr_a_read(self, row, j, i, offset):
        context, config, vgprs = self.context, self.config, self.vgprs
        if config.single_lds_base:
            static_offset = (
                i * config.wave_group[0] * config.mfma[0] * self.stride_lds_elem_a * datatype_size(config.a_type)
                if config.trans_a
                else i * config.wave_group[0] * config.mfma[0] * datatype_size(config.a_type)
            )
            total_offset = offset + static_offset
            blk_a = getattr(config, "lds_block_size_per_pad_a", 0)
            pad_bytes_a = config.lds_pad_bytes[0]
            if blk_a > 0 and pad_bytes_a > 0:
                swap_bytes = config.lds_swap_offset_bytes if not config.single_buffer_lds else 0
                if swap_bytes > 0:
                    buf_base = (total_offset // swap_bytes) * swap_bytes
                    within_buf = total_offset % swap_bytes
                    total_offset = buf_base + within_buf + (within_buf // blk_a) * pad_bytes_a
                else:
                    total_offset += (total_offset // blk_a) * pad_bytes_a
            if config.ds_read_b128:
                dst = VgprRange(row, 4)
                return lambda: context.ds_read_b128(dst, Vgpr(vgprs.lr_addr_a[0][0]), total_offset)
            elif config.vector_ds_read:
                dst = VgprRange(row, 4)
                offset0 = total_offset // 8
                offset1 = (total_offset + self.step_k_bytes_a) // 8
                return lambda: context.ds_read2_b64(dst, Vgpr(vgprs.lr_addr_a[0][0]), offset0, offset1)
            else:
                dst = (
                    Vgpr(row)
                    if config.num_bytes_per_ds_read[0] == 4
                    else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
                )
                return lambda: context.ds_read_inst(config.num_bytes_per_ds_read[0])(
                    dst, Vgpr(vgprs.lr_addr_a[0][0]), total_offset
                )
        if config.vector_ds_read:
            dst = VgprRange(row, 4)
            offset0 = offset // 8
            offset1 = (offset + self.step_k_bytes_a) // 8
            return lambda: context.ds_read2_b64(dst, Vgpr(vgprs.lr_addr_a[j][i]), offset0, offset1)
        dst = (
            Vgpr(row)
            if config.num_bytes_per_ds_read[0] == 4
            else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
        )
        return lambda: context.ds_read_inst(config.num_bytes_per_ds_read[0])(
            dst, Vgpr(vgprs.lr_addr_a[j][i]), offset
        )

    def make_lr_b_read(self, row, j, i, offset, sub_half: Optional[int] = None):
        context, config, vgprs = self.context, self.config, self.vgprs
        if config.single_lds_base:
            vwb = config.vwb
            if not config.trans_b:
                col_step = (
                    ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb))
                    if vwb > 1
                    else (j * config.wave_group[1] * config.mfma[1])
                )
                static_offset = col_step * self.stride_lds_elem_b * datatype_size(config.b_type)
            else:
                static_offset = j * config.wave_group[1] * config.mfma[1] * datatype_size(config.b_type)
            total_offset = offset + static_offset
            if config.lds_block_size_per_pad_b > 0 and config.lds_pad_b > 0:
                pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                swap_bytes = config.lds_swap_offset_bytes if not config.single_buffer_lds else 0
                if swap_bytes > 0:
                    buf_base = (total_offset // swap_bytes) * swap_bytes
                    within_buf = total_offset % swap_bytes
                    total_offset = buf_base + within_buf + (within_buf // config.lds_block_size_per_pad_b) * pad_bytes
                else:
                    total_offset += (total_offset // config.lds_block_size_per_pad_b) * pad_bytes
            if config.ds_read_b128:
                if config.split_lds_read_b64:
                    half = 0 if sub_half is None else sub_half
                    dst = VgprRange(row + half * 2, 2)
                    return lambda: context.ds_read_b64(dst, Vgpr(vgprs.lr_addr_b[0][0]), total_offset + half * 8)
                dst = VgprRange(row, 4)
                return lambda: context.ds_read_b128(dst, Vgpr(vgprs.lr_addr_b[0][0]), total_offset)
            elif config.vector_ds_read:
                dst = VgprRange(row, 4)
                offset0 = total_offset // 8
                offset1 = (total_offset + self.step_k_bytes_b) // 8
                return lambda: context.ds_read2_b64(dst, Vgpr(vgprs.lr_addr_b[0][0]), offset0, offset1)
            else:
                dst = (
                    Vgpr(row)
                    if config.num_bytes_per_ds_read[1] == 4
                    else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
                )
                return lambda: context.ds_read_inst(config.num_bytes_per_ds_read[1])(
                    dst, Vgpr(vgprs.lr_addr_b[0][0]), total_offset
                )
        if config.vector_ds_read:
            dst = VgprRange(row, 4)
            offset0 = offset // 8
            offset1 = (offset + self.step_k_bytes_b) // 8
            return lambda: context.ds_read2_b64(dst, Vgpr(vgprs.lr_addr_b[j][i]), offset0, offset1)
        dst = (
            Vgpr(row)
            if config.num_bytes_per_ds_read[1] == 4
            else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
        )
        return lambda: context.ds_read_inst(config.num_bytes_per_ds_read[1])(
            dst, Vgpr(vgprs.lr_addr_b[j][i]), offset
        )

    def lr_a(self, k: int):
        config = self.config
        if config.direct_to_vgpr_a:
            return
        for j, col in enumerate(self.vgprs.valu_a[k]):
            for i, row in enumerate(col):
                self.make_lr_a_read(row, j, i, self.unrolled_lr_offset_a)()
        if config.vector_ds_read:
            self.unrolled_lr_offset_a += 2 * self.step_k_bytes_a
        elif not config.trans_a:
            self.unrolled_lr_offset_a += (
                config.mfma[3]
                * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                * datatype_size(config.a_type)
            )
        else:
            self.unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)

    def lr_a_row0(self, k: int):
        config, vgprs = self.config, self.vgprs
        if config.direct_to_vgpr_a:
            return
        if len(vgprs.valu_a[k]) > 0 and len(vgprs.valu_a[k][0]) > 0:
            row = vgprs.valu_a[k][0][0]
            self.make_lr_a_read(row, 0, 0, self.unrolled_lr_offset_a)()
        if config.vector_ds_read:
            self.unrolled_lr_offset_a += 2 * self.step_k_bytes_a
        elif not config.trans_a:
            self.unrolled_lr_offset_a += (
                config.mfma[3]
                * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                * datatype_size(config.a_type)
            )
        else:
            self.unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)

    def lr_b(self, k: int):
        config = self.config
        for j, col in enumerate(self.vgprs.valu_b[k]):
            for i, row in enumerate(col):
                self.make_lr_b_read(row, j, i, self.unrolled_lr_offset_b)()
        if config.direct_to_vgpr_a and not config.ds_read_b128:
            self.unrolled_lr_offset_b += 8
        elif config.vector_ds_read:
            self.unrolled_lr_offset_b += 2 * self.step_k_bytes_b
        elif not config.trans_b:
            self.unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
        else:
            self.unrolled_lr_offset_b += (
                config.mfma[3]
                * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                * datatype_size(config.b_type)
            )

    def lr_b_col0(self, k: int):
        config, vgprs = self.config, self.vgprs
        if len(vgprs.valu_b[k]) > 0:
            col = vgprs.valu_b[k][0]
            for i, row in enumerate(col):
                self.make_lr_b_read(row, 0, i, self.unrolled_lr_offset_b)()
        if config.vector_ds_read:
            self.unrolled_lr_offset_b += 2 * self.step_k_bytes_b
        elif not config.trans_b:
            self.unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
        else:
            self.unrolled_lr_offset_b += (
                config.mfma[3]
                * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                * datatype_size(config.b_type)
            )

    def lr_a_gen(self, k: int):
        config = self.config
        if config.direct_to_vgpr_a:
            return
        for j, col in enumerate(self.vgprs.valu_a[k]):
            for i, row in enumerate(col):
                yield self.make_lr_a_read(row, j, i, self.unrolled_lr_offset_a)
        if config.vector_ds_read:
            self.unrolled_lr_offset_a += 2 * self.step_k_bytes_a
        elif not config.trans_a:
            self.unrolled_lr_offset_a += (
                config.mfma[3]
                * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                * datatype_size(config.a_type)
            )
        else:
            self.unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)

    def lr_b_gen(self, k: int):
        config = self.config
        for j, col in enumerate(self.vgprs.valu_b[k]):
            for i, row in enumerate(col):
                yield self.make_lr_b_read(row, j, i, self.unrolled_lr_offset_b)
        if config.vector_ds_read:
            self.unrolled_lr_offset_b += 2 * self.step_k_bytes_b
        elif not config.trans_b:
            self.unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
        else:
            self.unrolled_lr_offset_b += (
                config.mfma[3]
                * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                * datatype_size(config.b_type)
            )

    def swap_lds_addr(self):
        if self.config.single_buffer_lds:
            return
        context, sgprs, config = self.context, self.sgprs, self.config
        context.comment("dynamic swap lds read and write addresses")
        N = 2 if config.direct_to_vgpr_a else (config.vmem_stage + 1)
        offset = config.lds_swap_offset_bytes

        if N == 2:
            context.s_sub_i32(Sgpr(sgprs.lds_read_diff), 0, Sgpr(sgprs.lds_read_diff))
            context.s_sub_i32(Sgpr(sgprs.lds_write_diff), 0, Sgpr(sgprs.lds_write_diff))
        else:
            context.s_add_i32(Sgpr(sgprs.lds_read_ptr), Sgpr(sgprs.lds_read_ptr), 1)
            context.s_cmp_eq_u32(Sgpr(sgprs.lds_read_ptr), N)
            context.s_mov_b32(Sgpr(sgprs.lds_read_diff), offset)
            context.s_cselect_b32(Sgpr(sgprs.lds_read_diff), -(N - 1) * offset, Sgpr(sgprs.lds_read_diff))
            context.s_cselect_b32(Sgpr(sgprs.lds_read_ptr), 0, Sgpr(sgprs.lds_read_ptr))

            context.s_add_i32(Sgpr(sgprs.lds_write_ptr), Sgpr(sgprs.lds_write_ptr), 1)
            context.s_cmp_eq_u32(Sgpr(sgprs.lds_write_ptr), N)
            context.s_mov_b32(Sgpr(sgprs.lds_write_diff), offset)
            context.s_cselect_b32(Sgpr(sgprs.lds_write_diff), -(N - 1) * offset, Sgpr(sgprs.lds_write_diff))
            context.s_cselect_b32(Sgpr(sgprs.lds_write_ptr), 0, Sgpr(sgprs.lds_write_ptr))

        vgprs = self.vgprs
        if not config.direct_to_vgpr_a:
            if config.single_lds_base:
                context.v_add_i32(Vgpr(vgprs.lr_addr_a[0][0]), Vgpr(vgprs.lr_addr_a[0][0]), Sgpr(sgprs.lds_read_diff))
            else:
                for j, col in enumerate(vgprs.lr_addr_a):
                    for i, row in enumerate(col):
                        context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_read_diff))

        if config.single_lds_base:
            context.v_add_i32(Vgpr(vgprs.lr_addr_b[0][0]), Vgpr(vgprs.lr_addr_b[0][0]), Sgpr(sgprs.lds_read_diff))
        else:
            for j, col in enumerate(vgprs.lr_addr_b):
                for i, row in enumerate(col):
                    context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_read_diff))

        if not config.direct_to_vgpr_a:
            for j, col in enumerate(vgprs.lw_addr_a):
                for i, row in enumerate(col):
                    context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_write_diff))

        if config.direct_to_vgpr_a:
            context.v_add_i32(Vgpr(vgprs.lw_addr_b[0][0]), Vgpr(vgprs.lw_addr_b[0][0]), Sgpr(sgprs.lds_write_diff))
        else:
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_write_diff))


    def _emit_lw_addr_setup(self) -> None:
        context, config, opt, vgprs = self.context, self.config, self.opt, self.vgprs
        if not config.direct_to_vgpr_a:
            context.comment("lw_a")
            context.v_and_b32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_id), self.dim0_a // self.gl_num_elements_a - 1)
            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), self.gl_num_elements_a)
            context.v_lshrrev_b32(Vgpr(vgprs.t_col), int(math.log2(self.num_load_threads0_a)), Vgpr(vgprs.t_id))

            stride_lds_elem_a = self.stride_lds_elem_a
            for j, col in enumerate(vgprs.lw_addr_a):
                for i, row in enumerate(col):
                    with self.alloc_tmp_sgpr(1) as stmp:
                        context.comment(f"lw_addr_a_{i}_{j}")
                        context.s_mov_b32(stmp, j * self.num_load_threads1_a)
                        context.v_add_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                        context.s_mov_b32(stmp, stride_lds_elem_a)
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(row), stmp)
                        context.s_mov_b32(stmp, i * self.num_load_threads0_a * self.gl_num_elements_a)
                        context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.a_type))
                    blk_a = getattr(config, "lds_block_size_per_pad_a", 0)
                    pad_bytes_a = config.lds_pad_bytes[0]
                    if blk_a > 0 and pad_bytes_a > 0:
                        shift_div = int(math.log2(blk_a))
                        shift_mul = int(math.log2(pad_bytes_a))
                        with self.alloc_tmp_vgpr(1) as vtmp:
                            context.v_lshrrev_b32(vtmp, shift_div, Vgpr(row))
                            context.v_lshlrev_b32(vtmp, shift_mul, vtmp)
                            context.v_add_u32(Vgpr(row), Vgpr(row), vtmp)

        context.comment("lw_b")
        context.v_and_b32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_id), self.dim0_b // self.gl_num_elements_b - 1)
        context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), self.gl_num_elements_b)
        context.v_lshrrev_b32(Vgpr(vgprs.t_col), int(math.log2(self.num_load_threads0_b)), Vgpr(vgprs.t_id))

        stride_lds_elem_b = (
            config.tile_size[1]
            if config.lds_block_size_per_pad_b > 0
            else (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        ) if config.trans_b else (
            config.depth_k
            if config.lds_block_size_per_pad_b > 0
            else (config.depth_k + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        )
        self.stride_lds_elem_b = stride_lds_elem_b
        if config.direct_to_vgpr_a:
            row = vgprs.lw_addr_b[0][0]
            with self.alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, stride_lds_elem_b)
                context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
            context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
            context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))
            if config.lds_block_size_per_pad_b > 0 and config.lds_pad_b > 0:
                shift_div = int(math.log2(config.lds_block_size_per_pad_b))
                pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                shift_mul = int(math.log2(pad_bytes))
                with self.alloc_tmp_vgpr(1) as vtmp:
                    context.v_lshrrev_b32(vtmp, shift_div, Vgpr(row))
                    context.v_lshlrev_b32(vtmp, shift_mul, vtmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), vtmp)
        else:
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    with self.alloc_tmp_sgpr(1) as stmp:
                        context.comment(f"lw_addr_b_{i}_{j}")
                        context.s_mov_b32(stmp, j * self.num_load_threads1_b)
                        context.v_add_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                        context.s_mov_b32(stmp, stride_lds_elem_b)
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(row), stmp)
                        context.s_mov_b32(stmp, i * self.num_load_threads0_b * self.gl_num_elements_b)
                        context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))
                    if config.lds_block_size_per_pad_b > 0 and config.lds_pad_b > 0:
                        shift_div = int(math.log2(config.lds_block_size_per_pad_b))
                        pad_bytes = config.lds_pad_bytes[1]
                        shift_mul = int(math.log2(pad_bytes))
                        with self.alloc_tmp_vgpr(1) as vtmp:
                            context.v_lshrrev_b32(vtmp, shift_div, Vgpr(row))
                            context.v_lshlrev_b32(vtmp, shift_mul, vtmp)
                            context.v_add_u32(Vgpr(row), Vgpr(row), vtmp)

        if opt.map_k_idx:
            self.set_next_gl_soffsets_from_k_idx(0)

    def _emit_lr_addr_setup(self) -> None:
        context, config, vgprs = self.context, self.config, self.vgprs
        context.label(self.lbl("lds_wave_offsets"))
        context.comment("lds read addresses: wave offsets")
        context.v_lshrrev_b32(Vgpr(vgprs.w_id), 6, Vgpr(vgprs.t_id))
        context.v_and_b32(Vgpr(vgprs.wt_id), config.wavefront_size - 1, Vgpr(vgprs.t_id))
        context.v_lshrrev_b32(Vgpr(vgprs.w_col), int(math.log2(config.wave_group[0])), Vgpr(vgprs.w_id))
        context.v_mul_lo_u32(Vgpr(vgprs.w_col), Vgpr(vgprs.w_col), config.mfma[1])
        context.v_and_b32(Vgpr(vgprs.w_row), config.wave_group[0] - 1, Vgpr(vgprs.w_id))
        context.v_mul_lo_u32(Vgpr(vgprs.w_row), Vgpr(vgprs.w_row), config.mfma[0])

        if not config.direct_to_vgpr_a:
            context.comment("lds read addresses: thread offsets a")
            context.v_and_b32(Vgpr(vgprs.t_row), config.mfma[0] - 1, Vgpr(vgprs.wt_id))
            context.v_lshrrev_b32(Vgpr(vgprs.t_col), int(math.log2(config.mfma[0])), Vgpr(vgprs.wt_id))
            elements_per_lr_a = (
                16 // datatype_size(config.a_type)
                if config.ds_read_b128
                else config.num_elements_per_ds_read[0]
            )
            if elements_per_lr_a > 1:
                context.v_lshlrev_b32(Vgpr(vgprs.t_col), int(math.log2(elements_per_lr_a)), Vgpr(vgprs.t_col))
            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.w_row))

            stride_lds_elem_a = self.stride_lds_elem_a
            if config.single_lds_base:
                row = vgprs.lr_addr_a[0][0]
                with self.alloc_tmp_sgpr(1) as stmp:
                    context.s_mov_b32(stmp, stride_lds_elem_a)
                    if not config.trans_a:
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                        context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                    else:
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                        context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.a_type))
                    blk_a = getattr(config, "lds_block_size_per_pad_a", 0)
                    pad_bytes_a = config.lds_pad_bytes[0]
                    if blk_a > 0 and pad_bytes_a > 0:
                        shift_div = int(math.log2(blk_a))
                        shift_mul = int(math.log2(pad_bytes_a))
                        with self.alloc_tmp_vgpr(1) as vtmp:
                            context.v_lshrrev_b32(vtmp, shift_div, Vgpr(row))
                            context.v_lshlrev_b32(vtmp, shift_mul, vtmp)
                            context.v_add_u32(Vgpr(row), Vgpr(row), vtmp)
            else:
                for j, col in enumerate(vgprs.lr_addr_a):
                    for i, row in enumerate(col):
                        with self.alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, stride_lds_elem_a)
                            if not config.trans_a:
                                context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                                context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                            else:
                                context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                                context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                            context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.a_type))
                            context.s_mov_b32(stmp, config.wave_group[0] * config.mfma[0])
                            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)

        context.comment("lds read addresses: thread offsets b")
        context.v_and_b32(Vgpr(vgprs.t_col), config.mfma[1] - 1, Vgpr(vgprs.wt_id))
        vwb = config.vwb
        if vwb > 1 and not config.trans_b:
            context.v_lshlrev_b32(Vgpr(vgprs.t_col), int(math.log2(vwb)), Vgpr(vgprs.t_col))
        context.v_lshrrev_b32(Vgpr(vgprs.t_row), int(math.log2(config.mfma[1])), Vgpr(vgprs.wt_id))
        elements_per_lr_b = (
            16 // datatype_size(config.b_type)
            if (config.ds_read_b128 or config.direct_to_vgpr_a)
            else config.num_elements_per_ds_read[1]
        )
        if elements_per_lr_b > 1:
            context.v_lshlrev_b32(Vgpr(vgprs.t_row), int(math.log2(elements_per_lr_b)), Vgpr(vgprs.t_row))
        context.v_add_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), Vgpr(vgprs.w_col))

        if config.single_lds_base:
            row = vgprs.lr_addr_b[0][0]
            with self.alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, self.stride_lds_elem_b)
                if not config.trans_b:
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                else:
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))
                if config.lds_block_size_per_pad_b > 0 and config.lds_pad_b > 0:
                    shift_div = int(math.log2(config.lds_block_size_per_pad_b))
                    pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                    shift_mul = int(math.log2(pad_bytes))
                    with self.alloc_tmp_vgpr(1) as vtmp:
                        context.v_lshrrev_b32(vtmp, shift_div, Vgpr(row))
                        context.v_lshlrev_b32(vtmp, shift_mul, vtmp)
                        context.v_add_u32(Vgpr(row), Vgpr(row), vtmp)
                if config.vector_ds_read:
                    context.s_mov_b32(stmp, config.lds_offset_bytes[1])
                    context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
        else:
            for j, col in enumerate(vgprs.lr_addr_b):
                for i, row in enumerate(col):
                    with self.alloc_tmp_sgpr(1) as stmp:
                        context.s_mov_b32(stmp, self.stride_lds_elem_b)
                        if not config.trans_b:
                            context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                            context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                        else:
                            context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                            context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))
                        if config.vector_ds_read:
                            context.s_mov_b32(stmp, config.lds_offset_bytes[1])
                            context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
                        context.s_mov_b32(stmp, config.wave_group[1] * config.mfma[1])
                        context.v_add_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), stmp)

        context.comment("sync prefetch")
        context.s_waitcnt(lgkmcnt=0)
        context.s_barrier()
