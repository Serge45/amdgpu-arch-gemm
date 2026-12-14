from __future__ import annotations
from typing import Optional
import math

from generator.isa import (
    Sgpr,
    SgprRange,
    Vgpr,
    VgprRange,
)
from generator.config import (
    GemmSolutionConfig,
    datatype_size,
)
from generator.prologue import KernelState


class MemoryOps:
    """Encapsulates Global Load, DTVA, LDS Write, and LDS Read address setup and instruction generators."""

    def __init__(self, state: KernelState, gemm_config: GemmSolutionConfig) -> None:
        self.state = state
        self.context = state.context
        self.config = state.config
        self.opt = state.opt
        self.sgprs = state.sgprs
        self.vgprs = state.vgprs
        self.alloc_tmp_sgpr = state.alloc_tmp_sgpr
        self.alloc_tmp_vgpr = state.alloc_tmp_vgpr
        self.lbl = state.lbl

        self.bpe_log_a = int(math.log2(datatype_size(gemm_config.a_type)))
        self.bpe_log_b = int(math.log2(datatype_size(gemm_config.b_type)))

        config = self.config
        self.stride_lds_elem_b_lw = (
            config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type)
            if config.trans_b
            else config.depth_k + config.lds_pad_bytes[1] // datatype_size(config.b_type)
        )
        glvw_bytes_b = config.num_bytes_per_buffer_load[1]
        dim0_b = config.depth_k if not config.trans_b else config.tile_size[1]
        self.num_load_threads0_b = (dim0_b * datatype_size(config.b_type)) // glvw_bytes_b
        self.num_load_threads1_b = config.num_workitems // self.num_load_threads0_b
        self.gl_num_elements_b = glvw_bytes_b // datatype_size(config.b_type)

        self.gl_num_elements_a = 0
        self.num_load_threads0_a = 1
        self.num_load_threads1_a = 1
        self.dim0_a = 0
        self.dim0_b = dim0_b
        self.num_gl_insts = 0

        self.stride_lds_elem_a = (
            config.depth_k + config.lds_pad_bytes[0] // datatype_size(config.a_type)
            if config.trans_a
            else config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type)
        )
        self.stride_lds_elem_b = self.stride_lds_elem_b_lw

        self.unrolled_lr_offset_a, self.unrolled_lr_offset_b = (
            (0, 0) if config.vector_ds_read else config.lds_offset_bytes
        )
        self.step_k_bytes_a = (
            config.mfma[3]
            * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
            * datatype_size(config.a_type)
            if not config.trans_a
            else config.mfma[3] * datatype_size(config.a_type)
        )
        self.step_k_bytes_b = (
            config.mfma[3] * datatype_size(config.b_type)
            if not config.trans_b
            else (
                config.mfma[3]
                * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                * datatype_size(config.b_type)
            )
        )

    # ------------------------------------------------------------------
    # LDS Write (lw_a / lw_b)
    # ------------------------------------------------------------------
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
                    if getattr(config, "direct_to_vgpr_a", False)
                    else 0
                )
                if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
                    pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                    const_offset += (const_offset // config.lds_block_size_per_pad_b) * pad_bytes
                if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds:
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
                    if getattr(config, "direct_to_vgpr_a", False)
                    else 0
                )
                if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
                    pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                    const_offset += (const_offset // config.lds_block_size_per_pad_b) * pad_bytes
                if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds:
                    const_offset += lds_buf_idx * config.lds_swap_offset_bytes
                if getattr(config, "split_lds_write_b64", False) and config.num_bytes_per_buffer_load[1] == 16:
                    base_v = vgprs.gl_data_b[g_buf_idx][j][i]
                    for d in range(2):
                        v_pair = VgprRange(base_v + d * 2, 2)
                        yield self.make_lw_b_write_b64(row, v_pair, const_offset + d * 8), row, v_pair, group_idx, d
                elif getattr(config, "split_lds_write_b32", False) and config.num_bytes_per_buffer_load[1] == 16:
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

    # ------------------------------------------------------------------
    # Global Load & DTVA Address Calculation
    # ------------------------------------------------------------------
    def make_dtva_nn_load(self, dst, offset_idx):
        return lambda: self.context.buffer_load_inst(max(1, self.config.wave_tiling[0] // 2))(
            dst,
            Vgpr(self.vgprs.gl_offset_a[0][offset_idx]),
            SgprRange(self.sgprs.srd_a, 4),
            Sgpr(self.sgprs.gl_offset_a),
            0,
        )

    def gl_a_nn_step_gen(self, target_buf: int, u: int):
        valu_num_vgpr_a = max(1, self.config.wave_tiling[0] // 2)
        for c in range(4):
            offset_idx = 4 * u + c
            dst = (
                VgprRange(self.vgprs.valu_a[target_buf][0][c], valu_num_vgpr_a)
                if valu_num_vgpr_a > 1
                else Vgpr(self.vgprs.valu_a[target_buf][0][c])
            )
            yield self.make_dtva_nn_load(dst, offset_idx)

    def emit_permute_a(self, comp_buf: int):
        for node in self.make_perm_nodes_a(comp_buf):
            node.emit(self.context)

    def make_perm_nodes_a(self, comp_buf: int):
        from generator.scheduler import InstructionNode, InstType
        config, vgprs, sgprs, context = self.config, self.vgprs, self.sgprs, self.context
        num_pairs = config.wave_tiling[0] // 2
        reg_0 = vgprs.valu_a[comp_buf][0][0]
        reg_1 = vgprs.valu_a[comp_buf][0][1]
        reg_2 = vgprs.valu_a[comp_buf][0][2]
        reg_3 = vgprs.valu_a[comp_buf][0][3]
        nodes = []
        for p in range(num_pairs):
            dst_even = vgprs.v_perm_a[0][2 * p]
            dst_odd = vgprs.v_perm_a[0][2 * p + 1]

            def emit_pair(ctx=None, p=p, dst_even=dst_even, dst_odd=dst_odd, reg_0=reg_0, reg_1=reg_1, reg_2=reg_2, reg_3=reg_3):
                # Even MFMA row (2*p): s_perm_lo (0x05040100)
                context.v_perm_b32(
                    Vgpr(dst_even + 0),
                    Vgpr(reg_1 + p),
                    Vgpr(reg_0 + p),
                    Sgpr(sgprs.s_perm_lo),
                )
                context.v_perm_b32(
                    Vgpr(dst_even + 1),
                    Vgpr(reg_3 + p),
                    Vgpr(reg_2 + p),
                    Sgpr(sgprs.s_perm_lo),
                )
                # Odd MFMA row (2*p + 1): s_perm_hi (0x07060302)
                context.v_perm_b32(
                    Vgpr(dst_odd + 0),
                    Vgpr(reg_1 + p),
                    Vgpr(reg_0 + p),
                    Sgpr(sgprs.s_perm_hi),
                )
                context.v_perm_b32(
                    Vgpr(dst_odd + 1),
                    Vgpr(reg_3 + p),
                    Vgpr(reg_2 + p),
                    Sgpr(sgprs.s_perm_hi),
                )

            nodes.append(
                InstructionNode(
                    inst_type=InstType.VALU,
                    emit_fn=emit_pair,
                    latency=4,
                    def_regs=[VgprRange(dst_even, 2), VgprRange(dst_odd, 2)],
                    use_regs=[Vgpr(reg_0 + p), Vgpr(reg_1 + p), Vgpr(reg_2 + p), Vgpr(reg_3 + p)],
                    desc=f"perm_a_pair_{p}",
                )
            )
        return nodes

    def make_dtva_load(self, dst, row_idx, const_offset):
        return lambda: self.context.buffer_load_dwordx4(
            dst,
            Vgpr(self.vgprs.gl_offset_a[0][row_idx]),
            SgprRange(self.sgprs.srd_a, 4),
            Sgpr(self.sgprs.gl_offset_a),
            const_offset,
        )

    def gl_a_chunk_gen(self, target_buf_idx: int, pair_idx: int, start_row: int, count: int, const_base: int = 0):
        pair_k_bytes = pair_idx * (self.config.depth_k // 2) * datatype_size(self.config.a_type)
        for r in range(start_row, start_row + count):
            dst = VgprRange(self.vgprs.valu_a[target_buf_idx][0][r], 4)
            yield self.make_dtva_load(dst, r, const_base + pair_k_bytes)

    def gl_a_pair_gen(self, pair_idx: int, const_base: int = 0, target_buf_idx: int = None):
        t_buf = pair_idx if target_buf_idx is None else target_buf_idx
        yield from self.gl_a_chunk_gen(t_buf, pair_idx, 0, self.config.wave_tiling[0], const_base)

    def make_gl_a_load(self, dst, j, i, num_dwords_per_load):
        return lambda: self.context.buffer_load_inst(num_dwords_per_load)(
            dst,
            Vgpr(self.vgprs.gl_offset_a[j][i]),
            SgprRange(self.sgprs.srd_a, 4),
            Sgpr(self.sgprs.gl_offset_a),
            0,
        )

    def make_gl_b_load(self, dst, j, i, num_dwords_per_load):
        return lambda: self.context.buffer_load_inst(num_dwords_per_load)(
            dst,
            Vgpr(self.vgprs.gl_offset_b[j][i]),
            SgprRange(self.sgprs.srd_b, 4),
            Sgpr(self.sgprs.gl_offset_b),
            0,
        )

    def gl_a_gen(self, g_buf_idx: int = 0):
        config, vgprs = self.config, self.vgprs
        if getattr(config, "direct_to_vgpr_a", False):
            if not config.trans_a:
                for u in range(config.num_unrolled_iters):
                    yield from self.gl_a_nn_step_gen(u, u)
            else:
                yield from self.gl_a_pair_gen(0)
                yield from self.gl_a_pair_gen(1)
            return
        for j, col in enumerate(vgprs.gl_data_a[g_buf_idx]):
            for i, row in enumerate(col):
                num_dwords_per_load = self.gl_num_elements_a * datatype_size(config.a_type) // 4
                dst = VgprRange(row, num_dwords_per_load) if num_dwords_per_load > 1 else Vgpr(row)
                yield self.make_gl_a_load(dst, j, i, num_dwords_per_load)

    def gl_b_gen(self, g_buf_idx: int = 0):
        config, vgprs = self.config, self.vgprs
        for j, col in enumerate(vgprs.gl_data_b[g_buf_idx]):
            for i, row in enumerate(col):
                num_dwords_per_load = self.gl_num_elements_b * datatype_size(config.b_type) // 4
                dst = VgprRange(row, num_dwords_per_load) if num_dwords_per_load > 1 else Vgpr(row)
                yield self.make_gl_b_load(dst, j, i, num_dwords_per_load)

    def gl_a(self, g_buf_idx: int = 0):
        self.context.comment(f"gl_a {g_buf_idx}")
        for inst in self.gl_a_gen(g_buf_idx):
            inst()

    def gl_b(self, g_buf_idx: int = 0):
        self.context.comment(f"gl_b {g_buf_idx}")
        for inst in self.gl_b_gen(g_buf_idx):
            inst()

    def set_next_gl_soffset_a_from_k_idx(self, offset_idx=0):
        context, sgprs, config = self.context, self.sgprs, self.config
        context.comment(f"map k index A, offset_idx: {offset_idx}")
        with self.alloc_tmp_sgpr(1) as stmp:
            context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k_idx), Sgpr(sgprs.map_k_offset))
            if offset_idx != 0:
                context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), offset_idx)

            context.s_sub_i32(stmp, Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
            context.s_cmp_lt_u32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
            context.s_cselect_b32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), stmp)

            if not config.trans_a:
                context.s_mul_i32(stmp, Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.stride_a_1_bytes))
            else:
                context.s_lshl_b32(stmp, Sgpr(sgprs.mapped_k_idx), self.bpe_log_a)
            context.s_add_i32(Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a_base), stmp)

    def set_next_gl_soffset_b_from_k_idx(self, offset_idx=0):
        context, sgprs, config = self.context, self.sgprs, self.config
        context.comment(f"map k index B, offset_idx: {offset_idx}")
        with self.alloc_tmp_sgpr(1) as stmp:
            context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k_idx), Sgpr(sgprs.map_k_offset))
            if offset_idx != 0:
                context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), offset_idx)

            context.s_sub_i32(stmp, Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
            context.s_cmp_lt_u32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
            context.s_cselect_b32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), stmp)

            if not config.trans_b:
                context.s_lshl_b32(stmp, Sgpr(sgprs.mapped_k_idx), self.bpe_log_b)
            else:
                context.s_lshl_b32(stmp, Sgpr(sgprs.stride_b_1), self.bpe_log_b)
                context.s_mul_i32(stmp, Sgpr(sgprs.mapped_k_idx), stmp)
            context.s_add_i32(Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b_base), stmp)

    def set_next_gl_soffsets_from_k_idx(self, offset_idx=0):
        self.set_next_gl_soffset_a_from_k_idx(offset_idx)
        self.set_next_gl_soffset_b_from_k_idx(offset_idx)

    def gl_increments(self):
        context, sgprs, config = self.context, self.sgprs, self.config
        with self.alloc_tmp_sgpr(1) as stmp:
            context.comment("gl_offset increments for unrolled loop")
            if not config.trans_a:
                context.s_mul_i32(
                    stmp,
                    Sgpr(sgprs.stride_a_1),
                    config.depth_k * datatype_size(config.a_type),
                )
                context.s_add_i32(Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a), stmp)
            else:
                context.s_add_i32(
                    Sgpr(sgprs.gl_offset_a),
                    Sgpr(sgprs.gl_offset_a),
                    config.depth_k * datatype_size(config.a_type),
                )

            if not config.trans_b:
                context.s_add_i32(
                    Sgpr(sgprs.gl_offset_b),
                    Sgpr(sgprs.gl_offset_b),
                    config.depth_k * datatype_size(config.b_type),
                )
            else:
                context.s_mul_i32(
                    stmp,
                    Sgpr(sgprs.stride_b_1),
                    config.depth_k * datatype_size(config.b_type),
                )
                context.s_add_i32(Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b), stmp)

    def gl_increments_a(self):
        context, sgprs, config = self.context, self.sgprs, self.config
        with self.alloc_tmp_sgpr(1) as stmp:
            context.comment("gl_offset_a increment for unrolled loop")
            if not config.trans_a:
                context.s_mul_i32(
                    stmp,
                    Sgpr(sgprs.stride_a_1),
                    config.depth_k * datatype_size(config.a_type),
                )
                context.s_add_i32(Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a), stmp)
            else:
                context.s_add_i32(
                    Sgpr(sgprs.gl_offset_a),
                    Sgpr(sgprs.gl_offset_a),
                    config.depth_k * datatype_size(config.a_type),
                )

    def gl_increments_b(self):
        context, sgprs, config = self.context, self.sgprs, self.config
        with self.alloc_tmp_sgpr(1) as stmp:
            if not config.trans_b:
                context.s_add_i32(
                    Sgpr(sgprs.gl_offset_b),
                    Sgpr(sgprs.gl_offset_b),
                    config.depth_k * datatype_size(config.b_type),
                )
            else:
                context.s_mul_i32(
                    stmp,
                    Sgpr(sgprs.stride_b_1),
                    config.depth_k * datatype_size(config.b_type),
                )
                context.s_add_i32(Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b), stmp)

    def swap_lds_write_addr(self):
        if self.config.single_buffer_lds:
            return
        context, sgprs, vgprs = self.context, self.sgprs, self.vgprs
        context.comment("swap ds write address")
        context.s_mov_b32(Sgpr(sgprs.lds_start_addr), self.config.lds_swap_offset_bytes)
        for j, col in enumerate(vgprs.lw_addr_a):
            for i, row in enumerate(col):
                context.v_add_u32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_start_addr))

        if getattr(self.config, "direct_to_vgpr_a", False):
            context.v_add_u32(Vgpr(vgprs.lw_addr_b[0][0]), Vgpr(vgprs.lw_addr_b[0][0]), Sgpr(sgprs.lds_start_addr))
        else:
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    context.v_add_u32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_start_addr))

    # ------------------------------------------------------------------
    # LDS Read (lr_a / lr_b) & Swap
    # ------------------------------------------------------------------
    def make_lr_a_read(self, row, j, i, offset):
        context, config, vgprs = self.context, self.config, self.vgprs
        if getattr(config, "single_lds_base", False):
            static_offset = (
                i * config.wave_group[0] * config.mfma[0] * self.stride_lds_elem_a * datatype_size(config.a_type)
                if config.trans_a
                else i * config.wave_group[0] * config.mfma[0] * datatype_size(config.a_type)
            )
            total_offset = offset + static_offset
            if getattr(config, "ds_read_b128", False):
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
        if getattr(config, "single_lds_base", False):
            vwb = getattr(config, "vwb", 1)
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
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
                pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                swap_bytes = config.lds_swap_offset_bytes if not config.single_buffer_lds else 0
                if swap_bytes > 0:
                    buf_base = (total_offset // swap_bytes) * swap_bytes
                    within_buf = total_offset % swap_bytes
                    total_offset = buf_base + within_buf + (within_buf // config.lds_block_size_per_pad_b) * pad_bytes
                else:
                    total_offset += (total_offset // config.lds_block_size_per_pad_b) * pad_bytes
            if getattr(config, "ds_read_b128", False):
                if getattr(config, "split_lds_read_b64", False):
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
        if getattr(config, "direct_to_vgpr_a", False):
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
        if getattr(config, "direct_to_vgpr_a", False):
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
        if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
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
        if getattr(config, "direct_to_vgpr_a", False):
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
        N = 2 if getattr(config, "direct_to_vgpr_a", False) else (config.vmem_stage + 1)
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
        if not getattr(config, "direct_to_vgpr_a", False):
            if getattr(config, "single_lds_base", False):
                context.v_add_i32(Vgpr(vgprs.lr_addr_a[0][0]), Vgpr(vgprs.lr_addr_a[0][0]), Sgpr(sgprs.lds_read_diff))
            else:
                for j, col in enumerate(vgprs.lr_addr_a):
                    for i, row in enumerate(col):
                        context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_read_diff))

        if getattr(config, "single_lds_base", False):
            context.v_add_i32(Vgpr(vgprs.lr_addr_b[0][0]), Vgpr(vgprs.lr_addr_b[0][0]), Sgpr(sgprs.lds_read_diff))
        else:
            for j, col in enumerate(vgprs.lr_addr_b):
                for i, row in enumerate(col):
                    context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_read_diff))

        if not getattr(config, "direct_to_vgpr_a", False):
            for j, col in enumerate(vgprs.lw_addr_a):
                for i, row in enumerate(col):
                    context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_write_diff))

        if getattr(config, "direct_to_vgpr_a", False):
            context.v_add_i32(Vgpr(vgprs.lw_addr_b[0][0]), Vgpr(vgprs.lw_addr_b[0][0]), Sgpr(sgprs.lds_write_diff))
        else:
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    context.v_add_i32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_write_diff))

    # ------------------------------------------------------------------
    # Initial Setup & Prefetch Emission (called once in exact order)
    # ------------------------------------------------------------------
    def emit_init(self) -> None:
        context, config, opt, sgprs, vgprs = self.context, self.config, self.opt, self.sgprs, self.vgprs
        context.label(self.lbl("addr_calculations"))
        if getattr(config, "direct_to_vgpr_a", False):
            if not config.trans_a:
                context.comment("DTVA NN: 100% coalesced gl_addr_a calculation")
                context.v_lshrrev_b32(Vgpr(vgprs.t_row), 6, Vgpr(vgprs.t_id))
                context.v_and_b32(Vgpr(vgprs.t_col), 63, Vgpr(vgprs.t_id))

                with self.alloc_tmp_vgpr(1) as v_k_base:
                    context.v_lshrrev_b32(v_k_base, 4, Vgpr(vgprs.t_col))
                    k_grp_shift = 3 if config.vector_ds_read else 2
                    context.v_lshlrev_b32(v_k_base, k_grp_shift, v_k_base)
                    context.v_and_b32(Vgpr(vgprs.t_col), 15, Vgpr(vgprs.t_col))

                    m_wave_stride = config.wave_tiling[0] * config.mfma[0]
                    if (m_wave_stride & (m_wave_stride - 1)) == 0:
                        context.v_lshlrev_b32(Vgpr(vgprs.t_row), int(math.log2(m_wave_stride)), Vgpr(vgprs.t_row))
                    else:
                        with self.alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, m_wave_stride)
                            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)

                    if (config.wave_tiling[0] & (config.wave_tiling[0] - 1)) == 0:
                        context.v_lshlrev_b32(Vgpr(vgprs.t_col), int(math.log2(config.wave_tiling[0])), Vgpr(vgprs.t_col))
                    else:
                        with self.alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, config.wave_tiling[0])
                            context.v_mul_lo_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), stmp)

                    context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.t_col))
                    context.v_mul_lo_u32(v_k_base, v_k_base, Sgpr(sgprs.stride_a_1))
                    context.v_add_u32(v_k_base, v_k_base, Vgpr(vgprs.t_row))
                    context.v_lshlrev_b32(v_k_base, 1, v_k_base)

                    for i in range(16):
                        dst_reg = Vgpr(vgprs.gl_offset_a[0][i])
                        u = i // 4
                        c = i % 4
                        if config.vector_ds_read:
                            k_const = 32 * (u // 2) + 4 * (u % 2) + c
                        else:
                            k_const = 16 * u + c
                        if k_const == 0:
                            context.v_mov_b32(dst_reg, v_k_base)
                        else:
                            with self.alloc_tmp_sgpr(1) as stmp:
                                context.s_mov_b32(stmp, k_const)
                                context.s_mul_i32(stmp, stmp, Sgpr(sgprs.stride_a_1_bytes))
                                context.v_add_u32(dst_reg, v_k_base, stmp)
            else:
                context.comment("DTVA TN: gl_addr_a calculation")
                context.v_lshrrev_b32(Vgpr(vgprs.t_row), 6, Vgpr(vgprs.t_id))
                context.v_and_b32(Vgpr(vgprs.t_col), 63, Vgpr(vgprs.t_id))

                with self.alloc_tmp_vgpr(1) as v_k_base:
                    context.v_and_b32(v_k_base, 48, Vgpr(vgprs.t_col))
                    if self.bpe_log_a > 0:
                        context.v_lshrrev_b32(v_k_base, self.bpe_log_a, v_k_base)

                    context.v_and_b32(Vgpr(vgprs.t_col), 15, Vgpr(vgprs.t_col))
                    m_per_wave = config.wave_tiling[0] * config.mfma[0]
                    if (m_per_wave & (m_per_wave - 1)) == 0:
                        context.v_lshlrev_b32(Vgpr(vgprs.t_row), int(math.log2(m_per_wave)), Vgpr(vgprs.t_row))
                    else:
                        with self.alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, m_per_wave)
                            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                    context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.t_col))

                    for i in range(config.wave_tiling[0]):
                        dst_reg = Vgpr(vgprs.gl_offset_a[0][i])
                        with self.alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, 16 * i)
                            context.v_add_u32(dst_reg, Vgpr(vgprs.t_row), stmp)
                            context.v_mul_lo_u32(dst_reg, dst_reg, Sgpr(sgprs.stride_a_1))
                            context.v_add_u32(dst_reg, dst_reg, v_k_base)
                            if self.bpe_log_a > 0:
                                context.v_lshlrev_b32(dst_reg, self.bpe_log_a, dst_reg)
        else:
            self.gl_num_elements_a = config.num_bytes_per_buffer_load[0] // datatype_size(config.a_type)
            self.dim0_a = config.depth_k if config.trans_a else config.tile_size[0]
            self.num_load_threads0_a = self.dim0_a // self.gl_num_elements_a
            self.num_load_threads1_a = config.num_workitems // self.num_load_threads0_a
            context.v_and_b32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_id), self.dim0_a // self.gl_num_elements_a - 1)
            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), self.gl_num_elements_a)
            context.v_lshrrev_b32(Vgpr(vgprs.t_col), int(math.log2(self.num_load_threads0_a)), Vgpr(vgprs.t_id))

            for j, col in enumerate(vgprs.gl_offset_a):
                for i, row in enumerate(col):
                    with self.alloc_tmp_sgpr(1) as stmp:
                        context.comment(f"gl_addr_a_{i}_{j}")
                        context.s_mov_b32(stmp, j * self.num_load_threads1_a)
                        context.v_add_u32(Vgpr(vgprs.gl_offset_a[j][i]), Vgpr(vgprs.t_col), stmp)
                        context.v_mul_lo_u32(Vgpr(vgprs.gl_offset_a[j][i]), Vgpr(vgprs.gl_offset_a[j][i]), Sgpr(sgprs.stride_a_1))
                        context.v_add_u32(Vgpr(vgprs.gl_offset_a[j][i]), Vgpr(vgprs.gl_offset_a[j][i]), Vgpr(vgprs.t_row))
                        context.s_mov_b32(stmp, i * self.num_load_threads0_a * self.gl_num_elements_a)
                        context.v_add_u32(Vgpr(vgprs.gl_offset_a[j][i]), Vgpr(vgprs.gl_offset_a[j][i]), stmp)
                        context.v_mul_lo_u32(Vgpr(vgprs.gl_offset_a[j][i]), datatype_size(config.a_type), Vgpr(vgprs.gl_offset_a[j][i]))

        gl_num_elements_b = config.num_bytes_per_buffer_load[1] // datatype_size(config.b_type)
        dim0_b = config.tile_size[1] if config.trans_b else config.depth_k
        num_load_threads0_b = dim0_b // gl_num_elements_b
        num_load_threads1_b = config.num_workitems // num_load_threads0_b
        self.gl_num_elements_b = gl_num_elements_b
        self.dim0_b = dim0_b
        self.num_load_threads0_b = num_load_threads0_b
        self.num_load_threads1_b = num_load_threads1_b

        context.v_and_b32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_id), dim0_b // gl_num_elements_b - 1)
        context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), gl_num_elements_b)
        context.v_lshrrev_b32(Vgpr(vgprs.t_col), int(math.log2(num_load_threads0_b)), Vgpr(vgprs.t_id))

        for j, col in enumerate(vgprs.gl_offset_b):
            for i, row in enumerate(col):
                with self.alloc_tmp_sgpr(1) as stmp:
                    context.comment(f"gl_addr_b_{i}_{j}")
                    context.s_mov_b32(stmp, j * num_load_threads1_b)
                    context.v_add_u32(Vgpr(vgprs.gl_offset_b[j][i]), Vgpr(vgprs.t_col), stmp)
                    context.v_mul_lo_u32(Vgpr(vgprs.gl_offset_b[j][i]), Vgpr(vgprs.gl_offset_b[j][i]), Sgpr(sgprs.stride_b_1))
                    context.v_add_u32(Vgpr(vgprs.gl_offset_b[j][i]), Vgpr(vgprs.gl_offset_b[j][i]), Vgpr(vgprs.t_row))
                    context.s_mov_b32(stmp, i * num_load_threads0_b * gl_num_elements_b)
                    context.v_add_u32(Vgpr(vgprs.gl_offset_b[j][i]), Vgpr(vgprs.gl_offset_b[j][i]), stmp)
                    context.v_mul_lo_u32(Vgpr(vgprs.gl_offset_b[j][i]), datatype_size(config.b_type), Vgpr(vgprs.gl_offset_b[j][i]))

        self.num_gl_insts = len(list(self.gl_a_gen(0))) + len(list(self.gl_b_gen(0)))

        if not getattr(config, "direct_to_vgpr_a", False):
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

        context.comment("lw_b")
        context.v_and_b32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_id), dim0_b // gl_num_elements_b - 1)
        context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), gl_num_elements_b)
        context.v_lshrrev_b32(Vgpr(vgprs.t_col), int(math.log2(num_load_threads0_b)), Vgpr(vgprs.t_id))

        stride_lds_elem_b = (
            config.tile_size[1]
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0
            else (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        ) if config.trans_b else (
            config.depth_k
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0
            else (config.depth_k + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        )
        self.stride_lds_elem_b = stride_lds_elem_b
        if getattr(config, "direct_to_vgpr_a", False):
            row = vgprs.lw_addr_b[0][0]
            with self.alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, stride_lds_elem_b)
                context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
            context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
            context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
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
                        context.s_mov_b32(stmp, j * num_load_threads1_b)
                        context.v_add_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                        context.s_mov_b32(stmp, stride_lds_elem_b)
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(row), stmp)
                        context.s_mov_b32(stmp, i * num_load_threads0_b * gl_num_elements_b)
                        context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))

        if opt.map_k_idx:
            self.set_next_gl_soffsets_from_k_idx(0)

        if getattr(config, "direct_to_vgpr_a", False):
            if config.single_buffer_lds:
                if not config.trans_a:
                    context.comment("DTVA NN prefetch: issue Tile 0 A (all 4 steps) and B")
                    for u in range(config.num_unrolled_iters):
                        for inst in self.gl_a_nn_step_gen(target_buf=u, u=u):
                            inst()
                else:
                    context.comment("DTVA prefetch: issue Tile 0 A pair 0, pair 1 and B")
                    for inst in self.gl_a_pair_gen(0, const_base=0):
                        inst()
                    for inst in self.gl_a_pair_gen(1, const_base=0):
                        inst()
                self.gl_b(0)

                context.comment("DTVA prefetch: wait for Tile 0 loads")
                context.s_waitcnt(vmcnt=0)

                context.comment("DTVA prefetch: write Tile 0 B to LDS")
                self.lw_b(0)
                self.swap_lds_write_addr()

                if opt.map_k_idx:
                    self.set_next_gl_soffset_a_from_k_idx(1 * config.depth_k)
                    self.set_next_gl_soffset_b_from_k_idx(1 * config.depth_k)
                else:
                    self.gl_increments_a()
                    self.gl_increments_b()

                context.comment("DTVA prefetch: issue Tile 1 B")
                self.gl_b(0)

                if opt.map_k_idx:
                    self.set_next_gl_soffset_b_from_k_idx(2 * config.depth_k)
                else:
                    self.gl_increments_b()

                if getattr(config, "dtva_pgr2", False) and not (not config.single_buffer_lds and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False)):
                    context.comment("DTVA PGR2 prefetch: issue Tile 1 A pair 0 -> valu_a[2]")
                    for inst in self.gl_a_pair_gen(0, const_base=0, target_buf_idx=2):
                        inst()

                context.comment("DTVA prefetch: sync LDS for B")
                context.s_waitcnt(lgkmcnt=0)
                context.s_barrier()
            else:
                context.comment("PGR2 DTVA prefetch: issue Tile 0 A and Tile 0 B")
                if not config.trans_a:
                    for u in range(config.num_unrolled_iters):
                        for inst in self.gl_a_nn_step_gen(target_buf=u, u=u):
                            inst()
                else:
                    for inst in self.gl_a_pair_gen(0, const_base=0):
                        inst()
                    for inst in self.gl_a_pair_gen(1, const_base=0):
                        inst()
                self.gl_b(0)

                context.comment("PGR2 DTVA prefetch: wait for Tile 0 loads")
                context.s_waitcnt(vmcnt=0)

                context.comment("PGR2 DTVA prefetch: write Tile 0 B to LDS Buffer 0")
                if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds:
                    self.lw_b(0, lds_buf_idx=0)
                else:
                    self.lw_b(0)

                context.comment("PGR2 DTVA prefetch: sync LDS for Buffer 0")
                context.s_waitcnt(lgkmcnt=0)
                context.s_barrier()

                if opt.map_k_idx:
                    self.set_next_gl_soffset_a_from_k_idx(1 * config.depth_k)
                    self.set_next_gl_soffset_b_from_k_idx(1 * config.depth_k)
                else:
                    self.gl_increments_a()
                    self.gl_increments_b()

                context.comment("PGR2 DTVA prefetch: issue Tile 1 B -> gl_data_b[0] (VGPR staged)")
                self.gl_b(0)

                if getattr(config, "dtva_pgr2", False) and not (not config.single_buffer_lds and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False)):
                    context.comment("DTVA PGR2 prefetch: issue Tile 1 A pair 0 -> valu_a[2]")
                    for inst in self.gl_a_pair_gen(0, const_base=0, target_buf_idx=2):
                        inst()

                if opt.map_k_idx:
                    self.set_next_gl_soffset_b_from_k_idx(2 * config.depth_k)
                else:
                    self.gl_increments_b()

                context.comment("PGR2 DTVA prefetch: issue Tile 2 B -> gl_data_b[1] (VGPR staged)")
                self.gl_b(1)

                if opt.map_k_idx:
                    self.set_next_gl_soffset_b_from_k_idx(3 * config.depth_k)
                else:
                    self.gl_increments_b()
        elif config.single_buffer_lds and config.vmem_stage >= 2:
            context.comment("triple-buffer prefetch: issue Tile 0 -> buf 0")
            self.gl_a(0)
            self.gl_b(0)
            if opt.map_k_idx:
                self.set_next_gl_soffsets_from_k_idx(1 * config.depth_k)
            else:
                self.gl_increments()

            context.comment("triple-buffer prefetch: issue Tile 1 -> buf 1")
            self.gl_a(1)
            self.gl_b(1)
            if opt.map_k_idx:
                self.set_next_gl_soffsets_from_k_idx(2 * config.depth_k)
            else:
                self.gl_increments()

            context.comment("triple-buffer prefetch: wait for Tile 0")
            context.s_waitcnt(vmcnt=self.num_gl_insts)

            context.comment("triple-buffer prefetch: write Tile 0 to LDS")
            self.lw_a(0)
            self.lw_b(0)

            context.comment("triple-buffer prefetch: issue Tile 2 -> buf 2")
            self.gl_a(2)
            self.gl_b(2)
            if opt.map_k_idx:
                self.set_next_gl_soffsets_from_k_idx(3 * config.depth_k)
            else:
                self.gl_increments()

            context.comment("triple-buffer prefetch: sync LDS")
            context.s_waitcnt(lgkmcnt=0)
            context.s_barrier()
        else:
            for stage in range(config.vmem_stage):
                context.comment(f"prefetch stage {stage}")
                reg_buf_idx = stage % 2
                self.gl_a(reg_buf_idx)
                self.gl_b(reg_buf_idx)

                context.s_waitcnt(vmcnt=0)
                self.lw_a(reg_buf_idx)
                self.lw_b(reg_buf_idx)

                if opt.map_k_idx:
                    self.set_next_gl_soffsets_from_k_idx((stage + 1) * config.depth_k)
                else:
                    self.gl_increments()

                self.swap_lds_write_addr()

            context.comment(f"outstanding prefetch stage {config.vmem_stage}")
            reg_buf_idx = config.vmem_stage % 2
            self.gl_a(reg_buf_idx)
            self.gl_b(reg_buf_idx)

            if opt.map_k_idx:
                self.set_next_gl_soffsets_from_k_idx((config.vmem_stage + 1) * config.depth_k)
            else:
                self.gl_increments()

        context.label(self.lbl("lds_wave_offsets"))
        context.comment("lds read addresses: wave offsets")
        context.v_lshrrev_b32(Vgpr(vgprs.w_id), 6, Vgpr(vgprs.t_id))
        context.v_and_b32(Vgpr(vgprs.wt_id), config.wavefront_size - 1, Vgpr(vgprs.t_id))
        context.v_lshrrev_b32(Vgpr(vgprs.w_col), int(math.log2(config.wave_group[0])), Vgpr(vgprs.w_id))
        context.v_mul_lo_u32(Vgpr(vgprs.w_col), Vgpr(vgprs.w_col), config.mfma[1])
        context.v_and_b32(Vgpr(vgprs.w_row), config.wave_group[0] - 1, Vgpr(vgprs.w_id))
        context.v_mul_lo_u32(Vgpr(vgprs.w_row), Vgpr(vgprs.w_row), config.mfma[0])

        if not getattr(config, "direct_to_vgpr_a", False):
            context.comment("lds read addresses: thread offsets a")
            context.v_and_b32(Vgpr(vgprs.t_row), config.mfma[0] - 1, Vgpr(vgprs.wt_id))
            context.v_lshrrev_b32(Vgpr(vgprs.t_col), int(math.log2(config.mfma[0])), Vgpr(vgprs.wt_id))
            elements_per_lr_a = (
                16 // datatype_size(config.a_type)
                if getattr(config, "ds_read_b128", False)
                else config.num_elements_per_ds_read[0]
            )
            if elements_per_lr_a > 1:
                context.v_lshlrev_b32(Vgpr(vgprs.t_col), int(math.log2(elements_per_lr_a)), Vgpr(vgprs.t_col))
            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.w_row))

            stride_lds_elem_a = self.stride_lds_elem_a
            if getattr(config, "single_lds_base", False):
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
        vwb = getattr(config, "vwb", 1)
        if vwb > 1 and not config.trans_b:
            context.v_lshlrev_b32(Vgpr(vgprs.t_col), int(math.log2(vwb)), Vgpr(vgprs.t_col))
        context.v_lshrrev_b32(Vgpr(vgprs.t_row), int(math.log2(config.mfma[1])), Vgpr(vgprs.wt_id))
        elements_per_lr_b = (
            16 // datatype_size(config.b_type)
            if (getattr(config, "ds_read_b128", False) or getattr(config, "direct_to_vgpr_a", False))
            else config.num_elements_per_ds_read[1]
        )
        if elements_per_lr_b > 1:
            context.v_lshlrev_b32(Vgpr(vgprs.t_row), int(math.log2(elements_per_lr_b)), Vgpr(vgprs.t_row))
        context.v_add_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), Vgpr(vgprs.w_col))

        self.stride_lds_elem_b = stride_lds_elem_b
        if getattr(config, "single_lds_base", False):
            row = vgprs.lr_addr_b[0][0]
            with self.alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, stride_lds_elem_b)
                if not config.trans_b:
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                else:
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))
                if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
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
                        context.s_mov_b32(stmp, stride_lds_elem_b)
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
