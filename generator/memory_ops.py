from __future__ import annotations
import math

from generator.isa import Sgpr
from generator.config import (
    GemmSolutionConfig,
    datatype_size,
)
from generator.prologue import KernelState
from generator.mem_global import GlobalLoadMixin
from generator.mem_lds import LdsOpsMixin
from generator.tail_k import min_pipelined_k


class MemoryOps(GlobalLoadMixin, LdsOpsMixin):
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
            (
                config.depth_k
                if getattr(config, "lds_block_size_per_pad_a", 0) > 0
                else (config.depth_k + config.lds_pad_bytes[0] // datatype_size(config.a_type))
            )
            if config.trans_a
            else (
                config.tile_size[0]
                if getattr(config, "lds_block_size_per_pad_a", 0) > 0
                else (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
            )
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


    def _emit_prefetch(self) -> None:
        context, config, opt = self.context, self.config, self.opt
        context.s_cmp_le_u32(Sgpr(self.sgprs.k), Sgpr(self.sgprs.k_idx))
        context.s_cbranch_scc1(self.lbl("small_k_entry"))
        with self.alloc_tmp_sgpr(1) as stmp:
            context.s_sub_i32(stmp, Sgpr(self.sgprs.k), Sgpr(self.sgprs.k_idx))
            context.s_cmp_lt_u32(stmp, min_pipelined_k(config))
        context.s_cbranch_scc1(self.lbl("small_k_entry"))
        if not config.trans_a or config.trans_b:
            with self.alloc_tmp_sgpr(1) as stmp:
                if not config.trans_a:
                    context.s_add_i32(stmp, Sgpr(self.sgprs.row_idx), config.tile_size[0])
                    context.s_cmp_gt_u32(stmp, Sgpr(self.sgprs.m))
                    context.s_cbranch_scc1(self.lbl("small_k_entry"))
                if config.trans_b:
                    context.s_add_i32(stmp, Sgpr(self.sgprs.col_idx), config.tile_size[1])
                    context.s_cmp_gt_u32(stmp, Sgpr(self.sgprs.n))
                    context.s_cbranch_scc1(self.lbl("small_k_entry"))
        if config.direct_to_vgpr_a:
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

                if config.dtva_pgr2 and not (not config.single_buffer_lds and config.ds_read_b128 and not config.split_lds_read_b64):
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
                if config.direct_to_vgpr_a and not config.single_buffer_lds:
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

                if config.dtva_pgr2 and not (not config.single_buffer_lds and config.ds_read_b128 and not config.split_lds_read_b64):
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

    def emit_init(self) -> None:
        self._emit_gl_addr_setup()
        self._emit_lw_addr_setup()
        self._emit_prefetch()
        self._emit_lr_addr_setup()
