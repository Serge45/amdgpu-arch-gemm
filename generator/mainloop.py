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
from generator.mainloop_dtva import DtvaPipelineMixin
from generator.mainloop_standard import StandardPipelineMixin
from generator.tail_k import emit_tail_k


def roundrobin(*iterables):
    iterators = map(iter, iterables)
    for num_active in range(len(iterables), 0, -1):
        iterators = cycle(islice(iterators, num_active))
        yield from map(next, iterators)


class MainloopEmitter(DtvaPipelineMixin, StandardPipelineMixin):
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
                if self.config.direct_to_vgpr_a:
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
        emit_tail_k(self.state)

    def _emit_lds_ptr_init(self) -> None:
        context, config, sgprs = self.context, self.config, self.sgprs
        context.s_mov_b32(Sgpr(sgprs.lds_read_ptr), 0)
        context.s_mov_b32(Sgpr(sgprs.lds_write_ptr), 0 if config.single_buffer_lds else config.vmem_stage)
        if config.single_buffer_lds:
            context.s_mov_b32(Sgpr(sgprs.lds_read_diff), 0)
            context.s_mov_b32(Sgpr(sgprs.lds_write_diff), 0)
        elif config.vmem_stage == 1 or config.direct_to_vgpr_a:
            if not (config.direct_to_vgpr_a and not config.single_buffer_lds):
                context.s_mov_b32(Sgpr(sgprs.lds_read_diff), -config.lds_swap_offset_bytes)
                context.s_mov_b32(
                    Sgpr(sgprs.lds_write_diff),
                    -config.lds_swap_offset_bytes if config.direct_to_vgpr_a else config.lds_swap_offset_bytes,
                )

    def _emit_initial_plr_prefetch(self) -> None:
        config, opt = self.config, self.opt
        if self.is_cross_plr:
            if config.direct_to_vgpr_a and not config.ds_read_b128:
                self.mem.lr_b(0)
                self.mem.lr_b(1)
            elif config.vector_ds_read:
                if config.disperse_reads:
                    self.mem.lr_a_row0(0)
                    self.mem.lr_b_col0(0)
                else:
                    self.mem.lr_a(0)
                    self.mem.lr_b(0)
            else:
                for u in range(opt.plr):
                    if config.disperse_reads and opt.plr == 1:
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
        if not config.direct_to_vgpr_a and config.disperse_reads and opt.plr == 1:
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
        if config.direct_to_vgpr_a and not config.trans_a:
            src_a = VgprRange(vgprs.v_perm_a[0][i], 2)
        elif config.direct_to_vgpr_a:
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

        if config.direct_to_vgpr_a and not config.ds_read_b128:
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
                if config.direct_to_vgpr_a and not config.trans_a:
                    src_a = VgprRange(vgprs.v_perm_a[0][i], 2)
                elif config.direct_to_vgpr_a:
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

                if config.direct_to_vgpr_a and not config.ds_read_b128:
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
        if config.direct_to_vgpr_a:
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
        if config.direct_to_vgpr_a and not config.single_buffer_lds and lds_buf_idx is not None:
            buf_offset = lds_buf_idx * config.lds_swap_offset_bytes
            if config.ds_read_b128:
                curr_offset = buf_offset + (2 * self.mem.step_k_bytes_b if k == 1 else 0)
            else:
                curr_offset = buf_offset + mem.unrolled_lr_offset_b
        else:
            curr_offset = mem.unrolled_lr_offset_b

        for j, col in enumerate(vgprs.valu_b[k]):
            for i, row in enumerate(col):
                fn = self.mem.make_lr_b_read(row, j, i, curr_offset, sub_half=sub_half)
                if config.ds_read_b128 and config.split_lds_read_b64:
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
        if config.direct_to_vgpr_a and not config.ds_read_b128:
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

    def _emit_iter_dag(self, lw_buf_idx: int, gl_buf_idx: int, vmcnt_wait: Optional[int], iter_k: int, no_load: bool = False) -> None:
        if self.config.direct_to_vgpr_a:
            self._emit_iter_dag_dtva(lw_buf_idx, gl_buf_idx, iter_k)
        else:
            self._emit_iter_dag_standard(lw_buf_idx, gl_buf_idx, vmcnt_wait, iter_k, no_load=no_load)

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

    def _emit_k_increment_and_branch(self, jump_target: Optional[str], branch_k_ahead: int = 1, exit_label: Optional[str] = None) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        with self.alloc_tmp_sgpr(2) as stmp_pair:
            stmp, s_k_full = stmp_pair.split()
            context.s_add_i32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k_idx), config.depth_k)

            if config.direct_to_vgpr_a:
                if opt.map_k_idx:
                    self.mem.set_next_gl_soffset_a_from_k_idx(1 * config.depth_k)
                else:
                    self.mem.gl_increments_a()
            elif opt.map_k_idx:
                self.mem.set_next_gl_soffsets_from_k_idx(2 * config.depth_k)
            else:
                self.mem.gl_increments()

            context.s_and_b32(s_k_full, Sgpr(sgprs.k), ~(config.depth_k - 1) & 0xFFFFFFFF)
            context.s_add_i32(stmp, Sgpr(sgprs.k_idx), branch_k_ahead * config.depth_k)
            context.s_cmp_lt_u32(stmp, s_k_full)
            if config.direct_to_vgpr_a:
                if jump_target:
                    context.s_cbranch_scc1(jump_target)
                else:
                    context.s_cbranch_scc0(lbl("prefetch_last_loop_0"))
            else:
                if jump_target:
                    context.s_cbranch_scc1(jump_target)
                else:
                    context.s_cbranch_scc0(exit_label or lbl("prefetch_last_loop"))

    def generate_loop_iteration(
        self,
        lw_buf_idx: int,
        gl_buf_idx: int,
        jump_target: str = None,
        vmcnt_wait: Optional[int] = None,
        iter_k: int = 0,
        no_load: bool = False,
        emit_branch: bool = True,
        branch_k_ahead: int = 1,
        exit_label: Optional[str] = None,
    ) -> None:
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
                self._emit_iter_dag(lw_buf_idx, gl_buf_idx, vmcnt_wait, iter_k, no_load=no_load)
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

        if emit_branch:
            self._emit_k_increment_and_branch(jump_target, branch_k_ahead=branch_k_ahead, exit_label=exit_label)

    def _emit_outer_loop(self) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        use_no_load = (
            not config.direct_to_vgpr_a
            and opt.level > 0
            and opt.scheduling_policy != SchedulingPolicy.ROUNDROBIN
        )
        if config.direct_to_vgpr_a:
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
            if use_no_load:
                with self.alloc_tmp_sgpr(2) as stmp_pair:
                    stmp, s_k_full = stmp_pair.split()
                    context.s_and_b32(s_k_full, Sgpr(sgprs.k), ~(config.depth_k - 1) & 0xFFFFFFFF)
                    context.s_add_i32(stmp, Sgpr(sgprs.k_idx), 3 * config.depth_k)
                    context.s_cmp_lt_u32(stmp, s_k_full)
                    context.s_cbranch_scc0(lbl("no_load_3b_1_2"))

                context.label(lbl("outer_loop"))
                self.generate_loop_iteration(
                    lw_buf_idx=1, gl_buf_idx=0, vmcnt_wait=2 * self.num_gl_insts,
                    branch_k_ahead=3, exit_label=lbl("no_load_3b_2_0"),
                )
                self.generate_loop_iteration(
                    lw_buf_idx=2, gl_buf_idx=1, vmcnt_wait=2 * self.num_gl_insts,
                    branch_k_ahead=3, exit_label=lbl("no_load_3b_0_1"),
                )
                self.generate_loop_iteration(
                    lw_buf_idx=0, gl_buf_idx=2, vmcnt_wait=2 * self.num_gl_insts,
                    jump_target=lbl("outer_loop"), branch_k_ahead=3,
                )

                saved_plr = self.plr_buf_idx
                for label_name, lw0, lw1, jump_to_tail in (
                    ("no_load_3b_1_2", 1, 2, True),
                    ("no_load_3b_2_0", 2, 0, True),
                    ("no_load_3b_0_1", 0, 1, False),
                ):
                    self.plr_buf_idx = saved_plr
                    context.label(lbl(label_name))
                    self.generate_loop_iteration(
                        lw_buf_idx=lw0, gl_buf_idx=0, vmcnt_wait=self.num_gl_insts,
                        no_load=True, emit_branch=False,
                    )
                    self.generate_loop_iteration(
                        lw_buf_idx=lw1, gl_buf_idx=0, vmcnt_wait=0,
                        no_load=True, emit_branch=False,
                    )
                    if jump_to_tail:
                        context.s_branch(lbl("prefetch_last_loop"))
            else:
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
            elif use_no_load:
                with self.alloc_tmp_sgpr(2) as stmp_pair:
                    stmp, s_k_full = stmp_pair.split()
                    context.s_and_b32(s_k_full, Sgpr(sgprs.k), ~(config.depth_k - 1) & 0xFFFFFFFF)
                    context.s_add_i32(stmp, Sgpr(sgprs.k_idx), 2 * config.depth_k)
                    context.s_cmp_lt_u32(stmp, s_k_full)
                    context.s_cbranch_scc0(lbl("no_load_b1"))

                context.label(lbl("outer_loop"))
                self.generate_loop_iteration(
                    lw_buf_idx=1, gl_buf_idx=0, branch_k_ahead=2, exit_label=lbl("no_load_b0"),
                )
                self.generate_loop_iteration(
                    lw_buf_idx=0, gl_buf_idx=1, jump_target=lbl("outer_loop"), branch_k_ahead=2,
                )

                saved_plr = self.plr_buf_idx
                context.label(lbl("no_load_b1"))
                self.generate_loop_iteration(
                    lw_buf_idx=1, gl_buf_idx=0, vmcnt_wait=0, no_load=True, emit_branch=False,
                )
                context.s_branch(lbl("prefetch_last_loop"))

                self.plr_buf_idx = saved_plr
                context.label(lbl("no_load_b0"))
                self.generate_loop_iteration(
                    lw_buf_idx=0, gl_buf_idx=1, vmcnt_wait=0, no_load=True, emit_branch=False,
                )
            else:
                context.label(lbl("outer_loop"))
                self.generate_loop_iteration(lw_buf_idx=1, gl_buf_idx=0)
                self.generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=1, jump_target=lbl("outer_loop"))

    def _emit_tail_drain(self) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        if not config.direct_to_vgpr_a:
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
                    loop_tracker.record_waitcnt(lgkmcnt=0)
                    next_plr_buf_idx = (self.plr_buf_idx + 1) % (opt.plr + 1)
                    mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                    mfma_nodes = self.make_mfma_node_list(mfma_buf_idx, u)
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
        if config.direct_to_vgpr_a:
            context.label(lbl("end_last_loop"))



def emit_mainloop(state: KernelState, mem: MemoryOps) -> None:
    """Emit K-loop prefetch, mainloop (DAG-scheduled or unscheduled), and tail drain."""
    MainloopEmitter(state, mem).emit()
