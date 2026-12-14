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

class DtvaPipelineMixin:
    """DTVA (Direct-to-VGPR A) DAG-scheduled mainloop and tail drain."""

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


    def _emit_iter_dag_dtva(self, lw_buf_idx: int, gl_buf_idx: int, iter_k: int) -> None:
        context, config, opt, sgprs, vgprs, agprs = (
            self.context, self.config, self.opt, self.sgprs, self.vgprs, self.agprs
        )
        mem, lbl = self.mem, self.lbl
        loop_tracker = WaitcntTracker()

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
