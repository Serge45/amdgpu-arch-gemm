from __future__ import annotations
from typing import Optional
from itertools import cycle, islice, zip_longest

from generator.isa import (
    Sgpr,
    SgprRange,
    Vgpr,
    VgprRange,
    AccVgprRange,
)
from generator.config import DataType, datatype_size
from generator.prologue import KernelState
from generator.memory_ops import MemoryOps
from generator.scheduler import (
    InstructionNode,
    InstType,
    BufferToken,
    BufferTokenType,
    WaitcntTracker,
    ModuloPipelineScheduler,
    SchedulingPolicy,
)


def roundrobin(*iterables):
    iterators = map(iter, iterables)
    for num_active in range(len(iterables), 0, -1):
        iterators = cycle(islice(iterators, num_active))
        yield from map(next, iterators)


class MainloopEmitter:
    """Emits K-loop prefetch, mainloop (DAG-scheduled or unscheduled), and tail drain."""

    def __init__(self, state: KernelState, mem: MemoryOps) -> None:
        self.state = state
        self.mem = mem
        self.context = state.context
        self.config = state.config
        self.opt = state.opt
        self.sgprs = state.sgprs
        self.vgprs = state.vgprs
        self.agprs = state.agprs
        self.alloc_tmp_sgpr = state.alloc_tmp_sgpr
        self.alloc_tmp_vgpr = state.alloc_tmp_vgpr
        self.lbl = state.lbl

        self.plr_buf_idx = 0
        self.is_cross_plr = bool(
            self.opt.plr
            and getattr(self.opt, "scheduling_policy", None)
            in (SchedulingPolicy.ROUNDROBIN, SchedulingPolicy.INTERLEAVED, SchedulingPolicy.DAG_PIPELINE, SchedulingPolicy.COLUMN_PIPELINE)
        )
        self.num_gl_insts = mem.num_gl_insts
        self.tile_k_bytes = self.config.depth_k * datatype_size(self.config.a_type)
        num_gl_buffers = max(2, self.config.vmem_stage + 1)
        self.gl_insts_per_iter = {
            b: [[] for _ in range(self.config.num_unrolled_iters)]
            for b in range(num_gl_buffers)
        }
        if self.opt.level:
            for b in range(num_gl_buffers):
                if getattr(self.config, "direct_to_vgpr_a", False):
                    if not self.config.trans_a:
                        for u in range(self.config.num_unrolled_iters):
                            self.gl_insts_per_iter[b][u] = list(mem.gl_a_nn_step_gen(u, u))
                    else:
                        self.gl_insts_per_iter[b][0] = []
                        self.gl_insts_per_iter[b][1] = list(mem.gl_a_pair_gen(0, const_base=self.tile_k_bytes))
                        self.gl_insts_per_iter[b][2] = []
                        self.gl_insts_per_iter[b][3] = list(mem.gl_a_pair_gen(1, const_base=self.tile_k_bytes))
                else:
                    gl_a_list = list(mem.gl_a_gen(b))
                    gl_b_list = list(mem.gl_b_gen(b))
                    all_gl = []
                    for a_inst, b_inst in zip_longest(gl_a_list, gl_b_list):
                        if a_inst:
                            all_gl.append(a_inst)
                        if b_inst:
                            all_gl.append(b_inst)
                    self.num_gl_insts = len(all_gl)
                    max_issue_iters = self.config.num_unrolled_iters - self.opt.plr - 1
                    if max_issue_iters <= 0:
                        max_issue_iters = 1
                    num_target_iters = max(1, max_issue_iters // 2)
                    for idx, inst in enumerate(all_gl):
                        iter_idx = idx % num_target_iters
                        self.gl_insts_per_iter[b][iter_idx].append(inst)

        self.dag_scheduler = ModuloPipelineScheduler(
            policy=self.opt.scheduling_policy,
            wave_tiling=self.config.wave_tiling,
        )

    def emit(self) -> None:
        self._emit_lds_ptr_init()
        self._emit_initial_plr_prefetch()
        self._emit_outer_loop()
        self._emit_tail_drain()

    def _emit_lds_ptr_init(self) -> None:
        context, config, sgprs = self.context, self.config, self.sgprs
        context.s_mov_b32(Sgpr(sgprs.lds_read_ptr), 0)
        context.s_mov_b32(Sgpr(sgprs.lds_write_ptr), 0 if config.single_buffer_lds else config.vmem_stage)
        if config.single_buffer_lds:
            context.s_mov_b32(Sgpr(sgprs.lds_read_diff), 0)
            context.s_mov_b32(Sgpr(sgprs.lds_write_diff), 0)
        elif config.vmem_stage == 1 or getattr(config, "direct_to_vgpr_a", False):
            if not (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds):
                context.s_mov_b32(Sgpr(sgprs.lds_read_diff), -config.lds_swap_offset_bytes)
                context.s_mov_b32(
                    Sgpr(sgprs.lds_write_diff),
                    -config.lds_swap_offset_bytes if getattr(config, "direct_to_vgpr_a", False) else config.lds_swap_offset_bytes,
                )

    def _emit_initial_plr_prefetch(self) -> None:
        config, opt = self.config, self.opt
        if self.is_cross_plr:
            if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
                self.mem.lr_b(0)
                self.mem.lr_b(1)
            elif config.vector_ds_read:
                if getattr(config, "disperse_reads", False):
                    self.mem.lr_a_row0(0)
                    self.mem.lr_b_col0(0)
                else:
                    self.mem.lr_a(0)
                    self.mem.lr_b(0)
            else:
                for u in range(opt.plr):
                    if getattr(config, "disperse_reads", False) and opt.plr == 1:
                        self.mem.lr_a_row0(self.plr_buf_idx)
                        self.mem.lr_b_col0(self.plr_buf_idx)
                    else:
                        self.mem.lr_a(self.plr_buf_idx)
                        self.mem.lr_b(self.plr_buf_idx)
                    self.plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)

    def mfma(self, k: int, u: Optional[int] = None):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        sub_idx = 2 if (config.vector_ds_read and u is not None and u % 2 == 1) else 0
        for j, col in enumerate(agprs.arpgs):
            for i, row in enumerate(col):
                if config.vector_ds_read:
                    src_a = VgprRange(vgprs.valu_a[k][0][i] + sub_idx, 2)
                    src_b = VgprRange(vgprs.valu_b[k][j][0] + sub_idx, 2)
                else:
                    src_a = (
                        Vgpr(vgprs.valu_a[k][0][i])
                        if config.num_bytes_per_ds_read[0] == 4
                        else VgprRange(vgprs.valu_a[k][0][i], config.num_bytes_per_ds_read[0] // 4)
                    )
                    src_b = (
                        Vgpr(vgprs.valu_b[k][j][0])
                        if config.num_bytes_per_ds_read[1] == 4
                        else VgprRange(vgprs.valu_b[k][j][0], config.num_bytes_per_ds_read[1] // 4)
                    )
                context.mfma_inst(config.mfma, dtype=config.a_type, b_dtype=config.b_type)(
                    AccVgprRange(row, agprs.num_reg_per_thread),
                    src_a,
                    src_b,
                    AccVgprRange(row, agprs.num_reg_per_thread),
                )

    from generator.scheduler import InstructionNode, InstType

    def make_col_premise_reads(self):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        nodes_a = []
        nodes_b = []
        if not getattr(config, "direct_to_vgpr_a", False) and getattr(config, "disperse_reads", False) and opt.plr == 1:
            offset_a = 0 if config.vector_ds_read else config.lds_offset_bytes[0]
            if len(vgprs.valu_a[0]) > 0:
                j = 0
                for i in range(1, len(vgprs.valu_a[0][j])):
                    row = vgprs.valu_a[0][j][i]
                    fn = self.mem.make_lr_a_read(row, j, i, offset_a)
                    dst = (
                        VgprRange(row, 4)
                        if config.vector_ds_read
                        else (
                            Vgpr(row)
                            if config.num_bytes_per_ds_read[0] == 4
                            else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
                        )
                    )
                    nodes_a.append(
                        InstructionNode(
                            inst_type=InstType.LDS_READ,
                            emit_fn=fn,
                            latency=40,
                            issue_latency=4,
                            def_regs=[dst],
                            use_regs=[Vgpr(vgprs.lr_addr_a[j][i])],
                            desc=f"disperse_lr_a_step0_row{i}",
                        )
                    )
            offset_b = 0 if config.vector_ds_read else config.lds_offset_bytes[1]
            for j in range(1, len(vgprs.valu_b[0])):
                for i, row in enumerate(vgprs.valu_b[0][j]):
                    fn = self.mem.make_lr_b_read(row, j, i, offset_b)
                    dst = (
                        VgprRange(row, 4)
                        if config.vector_ds_read
                        else (
                            Vgpr(row)
                            if config.num_bytes_per_ds_read[1] == 4
                            else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
                        )
                    )
                    nodes_b.append(
                        InstructionNode(
                            inst_type=InstType.LDS_READ,
                            emit_fn=fn,
                            latency=40,
                            issue_latency=4,
                            def_regs=[dst],
                            use_regs=[Vgpr(vgprs.lr_addr_b[j][i])],
                            desc=f"disperse_lr_b_step0_col{j}_{i}",
                        )
                    )
        return nodes_a, nodes_b

    def make_mfma_inst(self, row, k, j, i, u: Optional[int] = None, k_a: Optional[int] = None):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        sub_idx = 2 if (config.vector_ds_read and u is not None and u % 2 == 1) else 0
        actual_k_a = k if k_a is None else k_a
        if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
            src_a = VgprRange(vgprs.v_perm_a[0][i], 2)
        elif getattr(config, "direct_to_vgpr_a", False):
            sub_idx_a = 2 if (u is not None and u % 2 == 1) else 0
            src_a = VgprRange(vgprs.valu_a[actual_k_a][0][i] + sub_idx_a, 2)
        elif config.vector_ds_read:
            src_a = VgprRange(vgprs.valu_a[actual_k_a][0][i] + sub_idx, 2)
        else:
            src_a = (
                Vgpr(vgprs.valu_a[actual_k_a][0][i])
                if config.num_bytes_per_ds_read[0] == 4
                else VgprRange(vgprs.valu_a[actual_k_a][0][i], config.num_bytes_per_ds_read[0] // 4)
            )

        if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
            src_b = VgprRange(vgprs.valu_b[k][j][0], 2)
        elif config.vector_ds_read:
            src_b = VgprRange(vgprs.valu_b[k][j][0] + sub_idx, 2)
        else:
            src_b = (
                Vgpr(vgprs.valu_b[k][j][0])
                if config.num_bytes_per_ds_read[1] == 4
                else VgprRange(vgprs.valu_b[k][j][0], config.num_bytes_per_ds_read[1] // 4)
            )
        return lambda: context.mfma_inst(config.mfma, dtype=config.a_type, b_dtype=config.b_type)(
            AccVgprRange(row, agprs.num_reg_per_thread),
            src_a,
            src_b,
            AccVgprRange(row, agprs.num_reg_per_thread),
        )


    def mfma_gen(self, k, u: Optional[int] = None):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        for j, col in enumerate(agprs.arpgs):
            for i, row in enumerate(col):
                yield self.make_mfma_inst(row, k, j, i, u)

    def make_mfma_node_list(self, k: int, u: int, k_a: Optional[int] = None):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        nodes = []
        lat = 16 if (config.mfma[0] == 16 or config.a_type in (DataType.FP16, DataType.BF16, DataType.FP8, DataType.BF8, DataType.TF32, DataType.INT8)) else 32
        sub_idx = 2 if (config.vector_ds_read and u % 2 == 1) else 0
        actual_k_a = k if k_a is None else k_a
        for j, col in enumerate(agprs.arpgs):
            for i, row in enumerate(col):
                fn = self.make_mfma_inst(row, k, j, i, u, k_a=actual_k_a)
                if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                    src_a = VgprRange(vgprs.v_perm_a[0][i], 2)
                elif getattr(config, "direct_to_vgpr_a", False):
                    sub_idx_a = 2 if (u % 2 == 1) else 0
                    src_a = VgprRange(vgprs.valu_a[actual_k_a][0][i] + sub_idx_a, 2)
                elif config.vector_ds_read:
                    src_a = VgprRange(vgprs.valu_a[actual_k_a][0][i] + sub_idx, 2)
                else:
                    src_a = (
                        Vgpr(vgprs.valu_a[actual_k_a][0][i])
                        if config.num_bytes_per_ds_read[0] == 4
                        else VgprRange(vgprs.valu_a[actual_k_a][0][i], config.num_bytes_per_ds_read[0] // 4)
                    )

                if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
                    src_b = VgprRange(vgprs.valu_b[k][j][0], 2)
                elif config.vector_ds_read:
                    src_b = VgprRange(vgprs.valu_b[k][j][0] + sub_idx, 2)
                else:
                    src_b = (
                        Vgpr(vgprs.valu_b[k][j][0])
                        if config.num_bytes_per_ds_read[1] == 4
                        else VgprRange(vgprs.valu_b[k][j][0], config.num_bytes_per_ds_read[1] // 4)
                    )
                acc = AccVgprRange(row, agprs.num_reg_per_thread)
                nodes.append(
                    InstructionNode(
                        inst_type=InstType.MFMA_COMPUTE,
                        emit_fn=fn,
                        latency=lat,
                        issue_latency=4,
                        def_regs=[acc],
                        use_regs=[src_a, src_b, acc],
                        desc=f"mfma_u{u}_{j}_{i}",
                    )
                )
        return nodes

    def make_lr_nodes_a(self, k: int, u: int, g_buf: int):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        if getattr(config, "direct_to_vgpr_a", False):
            return []
        nodes = []
        for j, col in enumerate(vgprs.valu_a[k]):
            for i, row in enumerate(col):
                fn = self.mem.make_lr_a_read(row, j, i, mem.unrolled_lr_offset_a)
                dst = (
                    VgprRange(row, 4)
                    if config.vector_ds_read
                    else (
                        Vgpr(row)
                        if config.num_bytes_per_ds_read[0] == 4
                        else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
                    )
                )
                nodes.append(
                    InstructionNode(
                        inst_type=InstType.LDS_READ,
                        emit_fn=fn,
                        latency=40,
                        issue_latency=4,
                        def_regs=[dst],
                        use_regs=[Vgpr(vgprs.lr_addr_a[j][i])],
                        consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=g_buf, version=u)],
                        desc=f"lr_a_u{u}_{j}_{i}",
                    )
                )
        if config.vector_ds_read:
            mem.unrolled_lr_offset_a += 2 * self.mem.step_k_bytes_a
        elif not config.trans_a:
            mem.unrolled_lr_offset_a += (
                config.mfma[3]
                * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                * datatype_size(config.a_type)
            )
        else:
            mem.unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)
        return nodes

    def make_lr_nodes_b(self, k: int, u: int, g_buf: int, lds_buf_idx: Optional[int] = None, sub_half: Optional[int] = None):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        nodes = []
        if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds and lds_buf_idx is not None:
            buf_offset = lds_buf_idx * config.lds_swap_offset_bytes
            if getattr(config, "ds_read_b128", False):
                curr_offset = buf_offset + (2 * self.mem.step_k_bytes_b if k == 1 else 0)
            else:
                curr_offset = buf_offset + mem.unrolled_lr_offset_b
        else:
            curr_offset = mem.unrolled_lr_offset_b

        for j, col in enumerate(vgprs.valu_b[k]):
            for i, row in enumerate(col):
                fn = self.mem.make_lr_b_read(row, j, i, curr_offset, sub_half=sub_half)
                if getattr(config, "ds_read_b128", False) and getattr(config, "split_lds_read_b64", False):
                    half = 0 if sub_half is None else sub_half
                    dst = VgprRange(row + half * 2, 2)
                else:
                    dst = (
                        VgprRange(row, 4)
                        if config.vector_ds_read
                        else (
                            Vgpr(row)
                            if config.num_bytes_per_ds_read[1] == 4
                            else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
                        )
                    )
                nodes.append(
                    InstructionNode(
                        inst_type=InstType.LDS_READ,
                        emit_fn=fn,
                        latency=40,
                        issue_latency=4,
                        def_regs=[dst],
                        use_regs=[Vgpr(vgprs.lr_addr_b[j][i])],
                        consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=g_buf, version=u)],
                        desc=f"lr_b_u{u}_{j}_{i}",
                    )
                )
        if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
            mem.unrolled_lr_offset_b += 8
        elif config.vector_ds_read:
            mem.unrolled_lr_offset_b += 2 * self.mem.step_k_bytes_b
        elif not config.trans_b:
            mem.unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
        else:
            mem.unrolled_lr_offset_b += (
                config.mfma[3]
                * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                * datatype_size(config.b_type)
            )
        return nodes

    def emit_dtva_last_loop(self, comp_base: int, lds_buf_idx: int = 0):
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        if getattr(config, "ds_read_b128", False):
            mem.unrolled_lr_offset_b = 2 * self.mem.step_k_bytes_b if config.vector_ds_read else 0
        else:
            mem.unrolled_lr_offset_b = 64
        context.comment(f"DTVA last loop (comp_base={comp_base}, lds_buf_idx={lds_buf_idx})")
        context.s_waitcnt(vmcnt=0, lgkmcnt=0)
        loop_tracker = WaitcntTracker()
        for u in range(config.num_unrolled_iters):
            perm_nodes = self.mem.make_perm_nodes_a(comp_base + u) if not config.trans_a else []
            if getattr(config, "ds_read_b128", False):
                mfma_buf_idx = (u // 2) % 2
            else:
                mfma_buf_idx = u
            k_a = comp_base + (u // 2)
            mfma_nodes = self.make_mfma_node_list(mfma_buf_idx, u, k_a=k_a)
            lr_nodes_b = []
            if getattr(config, "ds_read_b128", False):
                lds_buf = lds_buf_idx if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                if getattr(config, "split_lds_read_b64", False):
                    if u == 0:
                        lr_nodes_b = self.make_lr_nodes_b(0, u, 0, lds_buf_idx=lds_buf, sub_half=1)
                    elif u == 1:
                        lr_nodes_b = self.make_lr_nodes_b(1, u, 0, lds_buf_idx=lds_buf, sub_half=0)
                    elif u == 2:
                        lr_nodes_b = self.make_lr_nodes_b(1, u, 0, lds_buf_idx=lds_buf, sub_half=1)
                elif u == 1:
                    lr_nodes_b = self.make_lr_nodes_b(1, u, 0, lds_buf_idx=lds_buf)
            else:
                if u == 0:
                    lr_nodes_b = self.make_lr_nodes_b(2, u, 0)
                elif u == 1:
                    lr_nodes_b = self.make_lr_nodes_b(3, u, 0)
            col_premise_reads_a, col_premise_reads_b = self.make_col_premise_reads() if u == 0 else ([], [])
            self.dag_scheduler.schedule_loop_step(
                ctx=context,
                tracker=loop_tracker,
                lr_nodes_a=[],
                lr_nodes_b=lr_nodes_b,
                mfma_nodes=mfma_nodes,
                gl_nodes=[],
                lw_nodes=[],
                col_premise_reads=col_premise_reads_b,
                col_premise_reads_a=col_premise_reads_a,
                perm_nodes_a=perm_nodes,
            )

    def _emit_iter_roundrobin(self, lw_buf_idx: int, gl_buf_idx: int, vmcnt_wait: Optional[int]) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        for u in range(config.num_unrolled_iters):
            next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
            mfma_iter = self.mfma_gen(u % (opt.plr + 1))
            if u + opt.plr < config.num_unrolled_iters:
                context.s_waitcnt(lgkmcnt=0)
                gl_iter = iter(self.gl_insts_per_iter[gl_buf_idx][u])
                for inst in roundrobin(
                    self.mem.lr_a_gen(self.plr_buf_idx),
                    self.mem.lr_b_gen(self.plr_buf_idx),
                    gl_iter,
                    mfma_iter,
                ):
                    if inst:
                        inst()
            else:
                if config.num_unrolled_iters - u == opt.plr:
                    context.s_waitcnt(lgkmcnt=0)
                    if config.single_buffer_lds:
                        context.s_barrier()
                    actual_vmcnt = vmcnt_wait if vmcnt_wait is not None else self.num_gl_insts
                    context.s_waitcnt(vmcnt=actual_vmcnt)
                    for inst in roundrobin(
                        self.mem.lw_a_gen(lw_buf_idx),
                        self.mem.lw_b_gen(lw_buf_idx),
                        mfma_iter,
                    ):
                        if inst:
                            inst()
                else:
                    context.s_waitcnt(lgkmcnt=0)
                    for inst in mfma_iter:
                        if inst:
                            inst()
            self.plr_buf_idx = next_plr_buf_idx
        self.mem.swap_lds_addr()
        context.s_waitcnt(lgkmcnt=0)
        context.s_barrier()
        if self.is_cross_plr:
            mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                (0, 0) if config.vector_ds_read else config.lds_offset_bytes
            )
            self.plr_buf_idx = 0
            for u in range(opt.plr):
                self.mem.lr_a(self.plr_buf_idx)
                self.mem.lr_b(self.plr_buf_idx)
                self.plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)

    def _emit_iter_dag(self, lw_buf_idx: int, gl_buf_idx: int, vmcnt_wait: Optional[int], iter_k: int) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        loop_tracker = WaitcntTracker()

        if getattr(config, "direct_to_vgpr_a", False):
            if getattr(config, "ds_read_b128", False):
                for j, col in enumerate(vgprs.valu_b[0]):
                    for i, row in enumerate(col):
                        dst = VgprRange(row, 2) if getattr(config, "split_lds_read_b64", False) else VgprRange(row, 4)
                        loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc="prologue_lr_b_0"))
            else:
                for j in range(len(vgprs.valu_b[0])):
                    for b_idx in (0, 1):
                        for i, row in enumerate(vgprs.valu_b[b_idx][j]):
                            dst = VgprRange(row, 2)
                            loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"prologue_lr_b_{b_idx}_{j}"))
            a_comp_base = (iter_k % 2) * (4 if not config.trans_a else 2)
            a_load_base = (1 - (iter_k % 2)) * (4 if not config.trans_a else 2)
            chunk = max(1, config.wave_tiling[0] // 2)

            for u in range(config.num_unrolled_iters):
                vmcnt_wait_val = None
                if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
                    if u == 0:
                        mem.unrolled_lr_offset_b = 64
                perm_nodes = []
                if not config.trans_a:
                    if iter_k > 0 and (u == 0 or u == 2):
                        step_wait = 16 if u == 2 else 19
                        context.s_waitcnt(vmcnt=step_wait)
                        loop_tracker.record_waitcnt(vmcnt=step_wait)
                    perm_nodes = self.mem.make_perm_nodes_a(a_comp_base + u)
                else:
                    if u == 0:
                        n_loads_a = 2 * config.wave_tiling[0]
                        n_loads_b = len(vgprs.lw_addr_b)
                        if getattr(config, "dtva_pgr2", False):
                            if not config.single_buffer_lds and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False):
                                step_wait = n_loads_b
                            else:
                                step_wait = (n_loads_a + 2 * n_loads_b) if not config.single_buffer_lds else (n_loads_a + n_loads_b)
                        else:
                            step_wait = (n_loads_a // 2) + n_loads_b
                        # For COLUMN_PIPELINE, step_wait will be handled inside schedule_loop_step at col 0
                        # to allow combining s_waitcnt vmcnt(...) lgkmcnt(...)
                        if self.dag_scheduler.policy != SchedulingPolicy.COLUMN_PIPELINE:
                            context.s_waitcnt(vmcnt=step_wait)
                            loop_tracker.record_waitcnt(vmcnt=step_wait)
                        else:
                            vmcnt_wait_val = step_wait

                if (u == 2 or u == 0) and self.dag_scheduler.policy != SchedulingPolicy.COLUMN_PIPELINE:
                    context.s_waitcnt(lgkmcnt=0)
                    loop_tracker.record_waitcnt(lgkmcnt=0)

                if getattr(config, "ds_read_b128", False):
                    mfma_buf_idx = (u // 2) % 2
                else:
                    mfma_buf_idx = u
                k_a = a_comp_base + (u // 2)
                mfma_nodes = self.make_mfma_node_list(mfma_buf_idx, u, k_a=k_a)

                lr_nodes_b = []
                if getattr(config, "ds_read_b128", False):
                    if getattr(config, "split_lds_read_b64", False):
                        lds_buf_curr = (iter_k % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                        lds_buf_next = ((iter_k + 1) % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                        if u == 0:
                            lr_nodes_b = self.make_lr_nodes_b(0, u, lw_buf_idx, lds_buf_idx=lds_buf_curr, sub_half=1)
                        elif u == 1:
                            lr_nodes_b = self.make_lr_nodes_b(1, u, lw_buf_idx, lds_buf_idx=lds_buf_curr, sub_half=0)
                        elif u == 2:
                            lr_nodes_b = self.make_lr_nodes_b(1, u, lw_buf_idx, lds_buf_idx=lds_buf_curr, sub_half=1)
                        elif u == 3:
                            lr_nodes_b = self.make_lr_nodes_b(0, u, lw_buf_idx, lds_buf_idx=lds_buf_next, sub_half=0)
                    else:
                        if u == 1:
                            lds_buf = (iter_k % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                            lr_nodes_b = self.make_lr_nodes_b(1, u, lw_buf_idx, lds_buf_idx=lds_buf)
                        elif u == 3:
                            lds_buf = ((iter_k + 1) % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                            lr_nodes_b = self.make_lr_nodes_b(0, u, lw_buf_idx, lds_buf_idx=lds_buf)
                else:
                    if u == 0:
                        lr_nodes_b = self.make_lr_nodes_b(2, u, lw_buf_idx)
                    elif u == 1:
                        lr_nodes_b = self.make_lr_nodes_b(3, u, lw_buf_idx)
                    elif u == 3:
                        lr_nodes_b = self.make_lr_nodes_b(0, u, lw_buf_idx) + self.make_lr_nodes_b(1, u, lw_buf_idx)

                if not config.trans_a:
                    if u == 0:
                        gl_a_insts = list(self.mem.gl_a_nn_step_gen(a_load_base + 0, 0)) + list(self.mem.gl_a_nn_step_gen(a_load_base + 1, 1))
                    elif u == 1:
                        gl_a_insts = list(self.mem.gl_a_nn_step_gen(a_load_base + 2, 2)) + list(self.mem.gl_a_nn_step_gen(a_load_base + 3, 3))
                    else:
                        gl_a_insts = []
                else:
                    if getattr(config, "dtva_pgr2", False):
                        self.tile_k_bytes = config.depth_k * datatype_size(config.a_type)
                        if not config.single_buffer_lds and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False):
                            wt0 = config.wave_tiling[0]
                            half_rows = wt0 // 2
                            if u == 0:
                                gl_a_insts = []
                                for r in range(half_rows):
                                    gl_a_insts.extend(self.mem.gl_a_chunk_gen(a_load_base + 0, 0, r, 1, const_base=0))
                                    gl_a_insts.extend(self.mem.gl_a_chunk_gen(a_load_base + 1, 1, r, 1, const_base=0))
                            elif u == 1:
                                gl_a_insts = []
                                for r in range(half_rows, wt0):
                                    gl_a_insts.extend(self.mem.gl_a_chunk_gen(a_load_base + 0, 0, r, 1, const_base=0))
                                    gl_a_insts.extend(self.mem.gl_a_chunk_gen(a_load_base + 1, 1, r, 1, const_base=0))
                            else:
                                gl_a_insts = []
                        elif u == 0:
                            # Issue next tile's pair 1 into the other buffer's second slot (retired at u=3 of prev iter)
                            gl_a_insts = list(self.mem.gl_a_pair_gen(1, const_base=0, target_buf_idx=a_load_base + 1))
                        elif u == 2:
                            # Issue next-next tile's pair 0 into current buffer's first slot (retired at u=1 of curr iter)
                            gl_a_insts = list(self.mem.gl_a_pair_gen(0, const_base=self.tile_k_bytes, target_buf_idx=a_comp_base + 0))
                        else:
                            gl_a_insts = []
                    else:
                        if u == 0:
                            gl_a_insts = list(self.mem.gl_a_pair_gen(0, const_base=0, target_buf_idx=a_load_base + 0))
                        elif u == 1:
                            gl_a_insts = list(self.mem.gl_a_pair_gen(1, const_base=0, target_buf_idx=a_load_base + 1))
                        else:
                            gl_a_insts = []

                gl_nodes = [
                    InstructionNode(
                        inst_type=InstType.VMEM_LOAD,
                        emit_fn=inst,
                        latency=300,
                        produced_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=gl_buf_idx, version=u)],
                        desc=f"gl_a_u{u}",
                        is_post_mfma=getattr(inst, "is_post_mfma", False),
                    )
                    for inst in gl_a_insts
                ]

                lw_nodes = []
                reload_nodes = []
                is_lw_step = (u == 2) if getattr(config, "direct_to_vgpr_a", False) else ((u == 0) if not config.single_buffer_lds else (u == 2))
                if is_lw_step:
                    lds_w_buf = ((iter_k + 1) % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else 0
                    lw_nodes = [
                        InstructionNode(
                            inst_type=InstType.LDS_WRITE,
                            emit_fn=inst_fn,
                            latency=20,
                            use_regs=[Vgpr(row), vdata],
                            consumed_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=lw_buf_idx, version=u)],
                            produced_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=lw_buf_idx, version=u)],
                            desc=f"lw_b_u{u}_g{g}_d{d}",
                            group_idx=g,
                            dword_idx=d,
                        )
                        for inst_fn, row, vdata, g, d in self.mem.lw_b_write_nodes_gen(lw_buf_idx, lds_buf_idx=lds_w_buf)
                    ]
                    reload_nodes = [
                        InstructionNode(
                            inst_type=InstType.VMEM_LOAD,
                            emit_fn=inst_fn,
                            latency=300,
                            def_regs=[vdata],
                            produced_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=lw_buf_idx, version=u)],
                            desc=f"reload_b_u{u}_g{g}",
                            group_idx=g,
                        )
                        for inst_fn, vdata, g in self.mem.reload_b_nodes_gen(lw_buf_idx)
                    ]
                    if getattr(config, "direct_to_vgpr_a", False):
                        if not config.single_buffer_lds:
                            if getattr(config, "dtva_pgr2", False) and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False):
                                vmcnt_wait_val = None
                            else:
                                vmcnt_wait_val = (2 * config.wave_tiling[0] + len(vgprs.lw_addr_b)) if (getattr(config, "dtva_pgr2", False) or iter_k > 0) else (config.wave_tiling[0] + len(vgprs.lw_addr_b))
                        else:
                            if not config.trans_a:
                                vmcnt_wait_val = 16 if iter_k == 0 else None
                            else:
                                n_loads_a = 2 * config.wave_tiling[0]
                                n_loads_b = len(vgprs.lw_addr_b)
                                vmcnt_wait_val = (n_loads_a + n_loads_b) - 1
                    elif config.single_buffer_lds:
                        if not config.trans_a:
                            vmcnt_wait_val = 16 if iter_k == 0 else None
                        else:
                            vmcnt_wait_val = config.wave_tiling[0]
                    else:
                        if iter_k > 0:
                            vmcnt_wait_val = 2 * config.wave_tiling[0]
                elif u == 0 and iter_k > 0 and config.single_buffer_lds and not getattr(config, "direct_to_vgpr_a", False):
                    if not config.trans_a:
                        vmcnt_wait_val = None
                    else:
                        vmcnt_wait_val = config.wave_tiling[0] + len(list(self.mem.gl_b_gen(0)))

                col_premise_reads_a, col_premise_reads_b = self.make_col_premise_reads() if u == 0 else ([], [])
                self.dag_scheduler.schedule_loop_step(
                    ctx=context,
                    tracker=loop_tracker,
                    lr_nodes_a=[],
                    lr_nodes_b=lr_nodes_b,
                    mfma_nodes=mfma_nodes,
                    gl_nodes=gl_nodes,
                    lw_nodes=lw_nodes,
                    reload_nodes=reload_nodes,
                    vmcnt_wait=vmcnt_wait_val,
                    col_premise_reads=col_premise_reads_b,
                    col_premise_reads_a=col_premise_reads_a,
                    perm_nodes_a=perm_nodes,
                )

                if is_lw_step:
                    if opt.map_k_idx:
                        offset_k = 3 * config.depth_k
                        self.mem.set_next_gl_soffset_b_from_k_idx(offset_k)
                    else:
                        self.mem.gl_increments_b()

                if u == 2:
                    context.s_waitcnt(lgkmcnt=0)
                    loop_tracker.record_waitcnt(lgkmcnt=0)
                    context.s_barrier()
                    if not (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds):
                        self.mem.swap_lds_addr()
                        mem.unrolled_lr_offset_b = 0
        else:
            if self.is_cross_plr:
                if config.vector_ds_read:
                    if not getattr(config, "direct_to_vgpr_a", False):
                        for j, col in enumerate(vgprs.valu_a[0]):
                            for i, row in enumerate(col):
                                if getattr(config, "disperse_reads", False) and i > 0:
                                    continue
                                dst = VgprRange(row, 4)
                                loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"prologue_lr_a_0"))
                    for j, col in enumerate(vgprs.valu_b[0]):
                        if getattr(config, "disperse_reads", False) and j > 0:
                            continue
                        for i, row in enumerate(col):
                            dst = VgprRange(row, 4)
                            loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"prologue_lr_b_0"))
                else:
                    for p in range(opt.plr):
                        for j, col in enumerate(vgprs.valu_a[p]):
                            for i, row in enumerate(col):
                                if getattr(config, "disperse_reads", False) and opt.plr == 1 and i > 0:
                                    continue
                                dst = Vgpr(row) if config.num_bytes_per_ds_read[0] == 4 else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
                                loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"prologue_lr_a_{p}"))
                        for j, col in enumerate(vgprs.valu_b[p]):
                            if getattr(config, "disperse_reads", False) and opt.plr == 1 and j > 0:
                                continue
                            for i, row in enumerate(col):
                                dst = Vgpr(row) if config.num_bytes_per_ds_read[1] == 4 else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
                                loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"prologue_lr_b_{p}"))

            for u in range(config.num_unrolled_iters):
                next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
                mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                mfma_nodes = self.make_mfma_node_list(mfma_buf_idx, u)
                col_premise_reads_a, col_premise_reads_b = self.make_col_premise_reads() if u == 0 else ([], [])

                if u + opt.plr < config.num_unrolled_iters:
                    if config.vector_ds_read:
                        if u % 2 == 1:
                            next_pair_buf = ((u + 1) // 2) % 2
                            lr_nodes_a = self.make_lr_nodes_a(next_pair_buf, u, lw_buf_idx)
                            lr_nodes_b = self.make_lr_nodes_b(next_pair_buf, u, lw_buf_idx)
                        else:
                            lr_nodes_a = []
                            lr_nodes_b = []
                    else:
                        lr_nodes_a = self.make_lr_nodes_a(self.plr_buf_idx, u, lw_buf_idx)
                        lr_nodes_b = self.make_lr_nodes_b(self.plr_buf_idx, u, lw_buf_idx)
                    gl_nodes = [
                        InstructionNode(
                            inst_type=InstType.VMEM_LOAD,
                            emit_fn=inst,
                            latency=300,
                            produced_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=gl_buf_idx, version=u)],
                            desc=f"gl_u{u}",
                            is_post_mfma=getattr(inst, "is_post_mfma", False),
                        )
                        for inst in self.gl_insts_per_iter[gl_buf_idx][u]
                    ]
                    lw_nodes = []
                    reload_nodes = []
                    vmcnt_wait_val = None
                    if getattr(config, "direct_to_vgpr_a", False) and u == 2:
                        lw_nodes = [
                            InstructionNode(
                                inst_type=InstType.LDS_WRITE,
                                emit_fn=inst_fn,
                                latency=20,
                                use_regs=[Vgpr(row), vdata],
                                consumed_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=0, version=u)],
                                produced_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=0, version=u)],
                                desc=f"lw_b_u{u}_g{g}_d{d}",
                                group_idx=g,
                                dword_idx=d,
                            )
                            for inst_fn, row, vdata, g, d in self.mem.lw_b_write_nodes_gen(0)
                        ]
                        reload_nodes = [
                            InstructionNode(
                                inst_type=InstType.VMEM_LOAD,
                                emit_fn=inst_fn,
                                latency=300,
                                def_regs=[vdata],
                                produced_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=0, version=u)],
                                desc=f"reload_b_u{u}_g{g}",
                                group_idx=g,
                            )
                            for inst_fn, vdata, g in self.mem.reload_b_nodes_gen(0)
                        ]
                        vmcnt_wait_val = len(list(self.mem.gl_a_pair_gen(0)))

                    self.dag_scheduler.schedule_loop_step(
                        ctx=context,
                        tracker=loop_tracker,
                        lr_nodes_a=lr_nodes_a,
                        lr_nodes_b=lr_nodes_b,
                        mfma_nodes=mfma_nodes,
                        gl_nodes=gl_nodes,
                        lw_nodes=lw_nodes,
                        reload_nodes=reload_nodes,
                        vmcnt_wait=vmcnt_wait_val,
                        col_premise_reads=col_premise_reads_b,
                        col_premise_reads_a=col_premise_reads_a,
                    )

                else:
                    if config.num_unrolled_iters - u == opt.plr:
                        if config.single_buffer_lds and not getattr(config, "barrier_reduction", False):
                            context.s_waitcnt(lgkmcnt=0)
                            context.s_barrier()
                        lw_nodes_a = [
                            InstructionNode(
                                inst_type=InstType.LDS_WRITE,
                                emit_fn=inst,
                                latency=20,
                                consumed_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=lw_buf_idx, version=u)],
                                produced_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=1 - lw_buf_idx, version=u)],
                                desc=f"lw_a_u{u}",
                            )
                            for inst in self.mem.lw_a_gen(lw_buf_idx)
                        ]
                        lw_nodes_b = [
                            InstructionNode(
                                inst_type=InstType.LDS_WRITE,
                                emit_fn=inst,
                                latency=20,
                                consumed_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=lw_buf_idx, version=u)],
                                produced_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=1 - lw_buf_idx, version=u)],
                                desc=f"lw_b_u{u}",
                            )
                            for inst in self.mem.lw_b_gen(lw_buf_idx)
                        ]
                        gl_nodes = []
                        actual_vmcnt = vmcnt_wait if vmcnt_wait is not None else self.num_gl_insts
                        self.dag_scheduler.schedule_loop_step(
                            ctx=context,
                            tracker=loop_tracker,
                            lr_nodes_a=[],
                            lr_nodes_b=[],
                            mfma_nodes=mfma_nodes,
                            gl_nodes=gl_nodes,
                            lw_nodes=lw_nodes_a + lw_nodes_b,
                            vmcnt_wait=actual_vmcnt,
                        )
                    else:
                        for node in mfma_nodes:
                            loop_tracker.check_and_emit_wait_for_uses(context, node)
                            node.emit(context)
                            loop_tracker.record_issue(node)
                self.plr_buf_idx = next_plr_buf_idx
            if not getattr(config, "direct_to_vgpr_a", False):
                self.mem.swap_lds_addr()
                context.s_waitcnt(lgkmcnt=0)
                context.s_barrier()
                if self.is_cross_plr:
                    mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                        (0, 0) if config.vector_ds_read else config.lds_offset_bytes
                    )
                    if config.vector_ds_read:
                        if getattr(config, "disperse_reads", False):
                            self.mem.lr_a_row0(0)
                            self.mem.lr_b_col0(0)
                        else:
                            self.mem.lr_a(0)
                            self.mem.lr_b(0)
                        if not getattr(config, "direct_to_vgpr_a", False):
                            for j, col in enumerate(vgprs.valu_a[0]):
                                for i, row in enumerate(col):
                                    if getattr(config, "disperse_reads", False) and i > 0:
                                        continue
                                    dst = VgprRange(row, 4)
                                    loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc="cross_lr_a_0"))
                        for j, col in enumerate(vgprs.valu_b[0]):
                            if getattr(config, "disperse_reads", False) and j > 0:
                                continue
                            for i, row in enumerate(col):
                                dst = VgprRange(row, 4)
                                loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc="cross_lr_b_0"))
                    else:
                        self.plr_buf_idx = 0
                        for u in range(opt.plr):
                            if getattr(config, "disperse_reads", False) and opt.plr == 1:
                                self.mem.lr_a_row0(self.plr_buf_idx)
                                self.mem.lr_b_col0(self.plr_buf_idx)
                            else:
                                self.mem.lr_a(self.plr_buf_idx)
                                self.mem.lr_b(self.plr_buf_idx)
                            for j, col in enumerate(vgprs.valu_a[self.plr_buf_idx]):
                                for i, row in enumerate(col):
                                    if getattr(config, "disperse_reads", False) and opt.plr == 1 and i > 0:
                                        continue
                                    dst = Vgpr(row) if config.num_bytes_per_ds_read[0] == 4 else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
                                    loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"cross_lr_a_{self.plr_buf_idx}"))
                            for j, col in enumerate(vgprs.valu_b[self.plr_buf_idx]):
                                if getattr(config, "disperse_reads", False) and opt.plr == 1 and j > 0:
                                    continue
                                for i, row in enumerate(col):
                                    dst = Vgpr(row) if config.num_bytes_per_ds_read[1] == 4 else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
                                    loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"cross_lr_b_{self.plr_buf_idx}"))
                            self.plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)

    def _emit_iter_plr_only(self) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        for u in range(config.num_unrolled_iters):
            next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
            if u + opt.plr < config.num_unrolled_iters:
                self.mem.lr_a(self.plr_buf_idx)
                self.mem.lr_b(self.plr_buf_idx)
                context.s_waitcnt(lgkmcnt=opt.plr * (config.wave_tiling[0] + config.wave_tiling[1]))
            else:
                context.s_waitcnt(lgkmcnt=0)
            mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
            self.mfma(mfma_buf_idx, u)
            self.plr_buf_idx = next_plr_buf_idx

    def _emit_iter_naive(self) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        for u in range(config.num_unrolled_iters):
            self.mem.lr_a(self.plr_buf_idx)
            self.mem.lr_b(self.plr_buf_idx)
            context.s_waitcnt(lgkmcnt=0)
            mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
            self.mfma(mfma_buf_idx, u)
            next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
            self.plr_buf_idx = next_plr_buf_idx

    def _emit_k_increment_and_branch(self, jump_target: Optional[str]) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        with self.alloc_tmp_sgpr(1) as stmp:
            context.s_add_i32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k_idx), config.depth_k)

            if getattr(config, "direct_to_vgpr_a", False):
                if opt.map_k_idx:
                    self.mem.set_next_gl_soffset_a_from_k_idx(1 * config.depth_k)
                else:
                    self.mem.gl_increments_a()
            elif opt.map_k_idx:
                self.mem.set_next_gl_soffsets_from_k_idx(2 * config.depth_k)
            else:
                self.mem.gl_increments()

            context.s_add_i32(stmp, Sgpr(sgprs.k_idx), config.depth_k)
            context.s_cmp_lt_u32(stmp, Sgpr(sgprs.k))
            if getattr(config, "direct_to_vgpr_a", False):
                if jump_target:
                    context.s_cbranch_scc1(jump_target)
                else:
                    context.s_cbranch_scc0(lbl("prefetch_last_loop_0"))
            else:
                if jump_target:
                    context.s_cbranch_scc1(jump_target)
                else:
                    context.s_cbranch_scc0(lbl("prefetch_last_loop"))

    def generate_loop_iteration(self, lw_buf_idx: int, gl_buf_idx: int, jump_target: str = None, vmcnt_wait: Optional[int] = None, iter_k: int = 0) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        context.comment(f"--- Loop Iteration (lw_buf_idx = {lw_buf_idx}, gl_buf_idx = {gl_buf_idx}) ---")
        if not self.is_cross_plr:
            mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                (0, 0) if config.vector_ds_read else config.lds_offset_bytes
            )
            self.plr_buf_idx = 0
            for u in range(opt.plr):
                self.mem.lr_a(self.plr_buf_idx)
                self.mem.lr_b(self.plr_buf_idx)
                self.plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)

        if opt.level:
            if opt.scheduling_policy == SchedulingPolicy.ROUNDROBIN:
                self._emit_iter_roundrobin(lw_buf_idx, gl_buf_idx, vmcnt_wait)
            else:
                self._emit_iter_dag(lw_buf_idx, gl_buf_idx, vmcnt_wait, iter_k)
        elif opt.plr:
            self._emit_iter_plr_only()
        else:
            self._emit_iter_naive()

        if opt.level == 0:
            self.mem.gl_a(gl_buf_idx)
            self.mem.gl_b(gl_buf_idx)
            context.comment("ds write")
            context.s_waitcnt(vmcnt=0)
            self.mem.lw_a(lw_buf_idx)
            self.mem.lw_b(lw_buf_idx)
            context.comment("swap lds")
            self.mem.swap_lds_addr()
            context.comment("wait for ds writes")
            context.s_waitcnt(lgkmcnt=0)
            context.s_barrier()

        self._emit_k_increment_and_branch(jump_target)

    def _emit_outer_loop(self) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        if getattr(config, "direct_to_vgpr_a", False):
            context.label(lbl("outer_loop"))
            lw_idx_1 = 0 if config.single_buffer_lds else 1
            self.generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=0, iter_k=0)
            self.generate_loop_iteration(lw_buf_idx=lw_idx_1, gl_buf_idx=1, jump_target=lbl("outer_loop"), iter_k=1)

            context.label(lbl("prefetch_last_loop_1"))
            self.emit_dtva_last_loop(comp_base=0, lds_buf_idx=0)
            context.s_branch(lbl("end_last_loop"))

            context.label(lbl("prefetch_last_loop_0"))
            base_0 = 4 if not config.trans_a else 2
            self.emit_dtva_last_loop(comp_base=base_0, lds_buf_idx=1)

            context.s_branch(lbl("end_last_loop"))
        elif config.single_buffer_lds and config.vmem_stage >= 2:
            context.label(lbl("outer_loop"))
            self.generate_loop_iteration(lw_buf_idx=1, gl_buf_idx=0, vmcnt_wait=2 * self.num_gl_insts)
            self.generate_loop_iteration(lw_buf_idx=2, gl_buf_idx=1, vmcnt_wait=2 * self.num_gl_insts)
            self.generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=2, vmcnt_wait=2 * self.num_gl_insts, jump_target=lbl("outer_loop"))
        else:
            start_buf_idx = config.vmem_stage % 2
            if start_buf_idx == 0:
                context.label(lbl("outer_loop"))
                self.generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=1)
                self.generate_loop_iteration(lw_buf_idx=1, gl_buf_idx=0, jump_target=lbl("outer_loop"))
            else:
                context.label(lbl("outer_loop"))
                self.generate_loop_iteration(lw_buf_idx=1, gl_buf_idx=0)
                self.generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=1, jump_target=lbl("outer_loop"))

    def _emit_tail_drain(self) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        if not getattr(config, "direct_to_vgpr_a", False):
            context.label(lbl("prefetch_last_loop"))
            context.comment("prefetch last loop")

        if not self.is_cross_plr:
            mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                (0, 0) if config.vector_ds_read else config.lds_offset_bytes
            )
            self.plr_buf_idx = 0
            if config.vector_ds_read:
                self.mem.lr_a(0)
                self.mem.lr_b(0)
            else:
                for u in range(opt.plr):
                    self.mem.lr_a(self.plr_buf_idx)
                    self.mem.lr_b(self.plr_buf_idx)
                    self.plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)

        if opt.level:
            if opt.scheduling_policy == SchedulingPolicy.ROUNDROBIN:
                for u in range(config.num_unrolled_iters):
                    context.s_waitcnt(lgkmcnt=0)
                    next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
                    mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                    mfma_iter = self.mfma_gen(mfma_buf_idx, u)
                    if u + opt.plr < config.num_unrolled_iters:
                        if config.vector_ds_read:
                            if u % 2 == 1:
                                next_pair_buf = ((u + 1) // 2) % 2
                                for inst in roundrobin(
                                    self.mem.lr_a_gen(next_pair_buf),
                                    self.mem.lr_b_gen(next_pair_buf),
                                    mfma_iter,
                                ):
                                    if inst:
                                        inst()
                            else:
                                for inst in mfma_iter:
                                    if inst:
                                        inst()
                        else:
                            for inst in roundrobin(
                                self.mem.lr_a_gen(self.plr_buf_idx),
                                self.mem.lr_b_gen(self.plr_buf_idx),
                                mfma_iter,
                            ):
                                if inst:
                                    inst()
                    else:
                        for inst in mfma_iter:
                            if inst:
                                inst()
                    self.plr_buf_idx = next_plr_buf_idx
            else:
                from generator.scheduler import (
                    InstructionNode,
                    InstType,
                    BufferToken,
                    BufferTokenType,
                    WaitcntTracker,
                    ModuloPipelineScheduler,
                )
                loop_tracker = WaitcntTracker()
                for u in range(config.num_unrolled_iters):
                    context.s_waitcnt(lgkmcnt=0)
                    next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
                    mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                    mfma_iter = list(self.mfma_gen(mfma_buf_idx, u))
                    mfma_nodes = [
                        InstructionNode(
                            inst_type=InstType.MFMA_COMPUTE,
                            emit_fn=inst,
                            latency=16 if config.mfma[0] == 16 else 32,
                            desc=f"mfma_u{u}",
                        )
                        for inst in mfma_iter
                    ]
                    col_premise_reads_a, col_premise_reads_b = self.make_col_premise_reads() if u == 0 else ([], [])
                    if u + opt.plr < config.num_unrolled_iters:
                        if config.vector_ds_read:
                            if u % 2 == 1:
                                next_pair_buf = ((u + 1) // 2) % 2
                                lr_nodes_a = [
                                    InstructionNode(
                                        inst_type=InstType.LDS_READ,
                                        emit_fn=inst,
                                        latency=40,
                                        consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=0, version=u)],
                                        desc=f"lr_a_u{u}",
                                    )
                                    for inst in self.mem.lr_a_gen(next_pair_buf)
                                ]
                                lr_nodes_b = [
                                    InstructionNode(
                                        inst_type=InstType.LDS_READ,
                                        emit_fn=inst,
                                        latency=40,
                                        consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=0, version=u)],
                                        desc=f"lr_b_u{u}",
                                    )
                                    for inst in self.mem.lr_b_gen(next_pair_buf)
                                ]
                            else:
                                lr_nodes_a = []
                                lr_nodes_b = []
                        else:
                            lr_nodes_a = [
                                InstructionNode(
                                    inst_type=InstType.LDS_READ,
                                    emit_fn=inst,
                                    latency=40,
                                    consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=0, version=u)],
                                    desc=f"lr_a_u{u}",
                                )
                                for inst in self.mem.lr_a_gen(self.plr_buf_idx)
                            ]
                            lr_nodes_b = [
                                InstructionNode(
                                    inst_type=InstType.LDS_READ,
                                    emit_fn=inst,
                                    latency=40,
                                    consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=0, version=u)],
                                    desc=f"lr_b_u{u}",
                                )
                                for inst in self.mem.lr_b_gen(self.plr_buf_idx)
                            ]
                        gl_nodes = []
                        self.dag_scheduler.schedule_loop_step(
                            ctx=context,
                            tracker=loop_tracker,
                            lr_nodes_a=lr_nodes_a,
                            lr_nodes_b=lr_nodes_b,
                            mfma_nodes=mfma_nodes,
                            gl_nodes=gl_nodes,
                            col_premise_reads=col_premise_reads_b,
                            col_premise_reads_a=col_premise_reads_a,
                        )
                    else:
                        for node in mfma_nodes:
                            node.emit(context)
                    self.plr_buf_idx = next_plr_buf_idx
        elif opt.plr:
            for u in range(config.num_unrolled_iters):
                context.s_waitcnt(lgkmcnt=0)
                mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                self.mfma(mfma_buf_idx, u)
                next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
                if u + opt.plr < config.num_unrolled_iters:
                    if config.vector_ds_read:
                        if u % 2 == 1:
                            next_pair_buf = ((u + 1) // 2) % 2
                            self.mem.lr_a(next_pair_buf)
                            self.mem.lr_b(next_pair_buf)
                    else:
                        self.mem.lr_a(self.plr_buf_idx)
                        self.mem.lr_b(self.plr_buf_idx)
                self.plr_buf_idx = next_plr_buf_idx
        else:
            for u in range(config.num_unrolled_iters):
                self.mem.lr_a(self.plr_buf_idx)
                self.mem.lr_b(self.plr_buf_idx)
                context.s_waitcnt(lgkmcnt=0)
                mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                self.mfma(mfma_buf_idx, u)
                next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
                self.plr_buf_idx = next_plr_buf_idx
        if getattr(config, "direct_to_vgpr_a", False):
            context.label(lbl("end_last_loop"))



def emit_mainloop(state: KernelState, mem: MemoryOps) -> None:
    """Emit K-loop prefetch, mainloop (DAG-scheduled or unscheduled), and tail drain."""
    MainloopEmitter(state, mem).emit()
