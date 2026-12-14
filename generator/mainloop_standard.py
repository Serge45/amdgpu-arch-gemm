from __future__ import annotations
from typing import Optional

from generator.isa import (
    Sgpr,
    Vgpr,
    VgprRange,
)
from generator.config import datatype_size
from generator.scheduler import (
    InstructionNode,
    InstType,
    BufferToken,
    BufferTokenType,
    WaitcntTracker,
    SchedulingPolicy,
)

class StandardPipelineMixin:
    """Standard LDS-buffered DAG-scheduled mainloop."""

    def _emit_iter_dag_standard(self, lw_buf_idx: int, gl_buf_idx: int, vmcnt_wait: Optional[int], iter_k: int) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        loop_tracker = WaitcntTracker()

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

