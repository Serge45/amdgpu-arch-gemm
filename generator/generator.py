from __future__ import annotations
from typing import Optional, List, Tuple, Dict
from contextlib import contextmanager
from io import StringIO
from enum import IntEnum
import subprocess
from dataclasses import dataclass
import math
from itertools import cycle, islice
import argparse
import yaml
import tomli_w


def roundrobin(*iterables):
    iterators = map(iter, iterables)
    for num_active in range(len(iterables), 0, -1):
        iterators = cycle(islice(iterators, num_active))
        yield from map(next, iterators)


from generator.isa import (
    DEFAULT_CLANG_PATH,
    MAX_LDS_NUM_BYTES,
    Gpr,
    GprRange,
    Vgpr,
    Sgpr,
    AccVgpr,
    VgprRange,
    SgprRange,
    AccVgprRange,
    GprPool,
    VgprPool,
    FunctionArgument,
    FunctionArgumentList,
    iter_kern_args,
    FunctionMeta,
    MultiKernelMeta,
    count_calls,
    count_gprs,
    GpuContext,
    gpu_function,
)
from generator.config import (
    DataType,
    datatype_size,
    GemmOptimizations,
    GemmSolutionConfig,
    get_magic_u32,
)
from generator.epilogue import emit_epilogue
from generator.prologue import (
    SgprAlloc,
    VgprAlloc,
    AgprAlloc,
    KernelState,
    sgpr_alloc,
    vgpr_alloc,
    agpr_alloc,
    emit_prologue,
)
from generator.memory_ops import MemoryOps


@gpu_function
def gemm(
    context: GpuContext,
    name: str,
    arch: str,
    config: GemmSolutionConfig,
    opt: GemmOptimizations,
    arguments: FunctionArgumentList,
    generate_parts: bool = False,
) -> str | Tuple[str, str, FunctionMeta]:
    meta = FunctionMeta(name, arguments)
    meta.group_segment_fixed_size = config.lds_usage_bytes
    meta.workgroup_size = (
        config.wave_group[0] * config.wave_group[1] * meta.wavefront_size
    )

    @contextmanager
    def alloc_tmp_sgpr(num_regs: int):
        sgpr = (
            SgprRange(context.sgpr_counter, num_regs)
            if num_regs > 1
            else Sgpr(context.sgpr_counter)
        )
        context.sgpr_counter += num_regs
        context.max_sgpr = max(context.max_sgpr, context.sgpr_counter)
        try:
            yield sgpr
        finally:
            context.sgpr_counter -= num_regs

    @contextmanager
    def alloc_tmp_vgpr(num_regs: int):
        vgpr = (
            VgprRange(context.vgpr_counter, num_regs)
            if num_regs > 1
            else Vgpr(context.vgpr_counter)
        )
        context.vgpr_counter += num_regs
        context.max_vgpr = max(context.max_vgpr, context.vgpr_counter)
        try:
            yield vgpr
        finally:
            context.vgpr_counter -= num_regs

    def header():
        return f"""
.amdgcn_target "amdgcn-amd-amdhsa--{arch}"
.text
"""

    def implementation(gemm_config: GemmSolutionConfig):
        lbl = lambda s: f".L_{name}_{s}"
        sgprs = sgpr_alloc(meta)
        agprs = agpr_alloc(config)
        vgprs = vgpr_alloc(config, opt)
        state = KernelState(
            context=context,
            name=name,
            arch=arch,
            config=config,
            opt=opt,
            meta=meta,
            sgprs=sgprs,
            vgprs=vgprs,
            agprs=agprs,
            alloc_tmp_sgpr=alloc_tmp_sgpr,
            alloc_tmp_vgpr=alloc_tmp_vgpr,
            lbl=lbl,
        )
        emit_prologue(state, gemm_config)
        mem = MemoryOps(state, gemm_config)
        mem.emit_init()
        gl_a_nn_step_gen = mem.gl_a_nn_step_gen
        gl_a_pair_gen = mem.gl_a_pair_gen
        gl_a_chunk_gen = mem.gl_a_chunk_gen
        lw_b_write_nodes_gen = mem.lw_b_write_nodes_gen
        reload_b_nodes_gen = mem.reload_b_nodes_gen
        gl_a_gen = mem.gl_a_gen
        gl_b_gen = mem.gl_b_gen
        lw_a_gen = mem.lw_a_gen
        lw_b_gen = mem.lw_b_gen
        make_lr_a_read = mem.make_lr_a_read
        make_lr_b_read = mem.make_lr_b_read
        step_k_bytes_a = mem.step_k_bytes_a
        step_k_bytes_b = mem.step_k_bytes_b
        lr_a = mem.lr_a
        lr_a_row0 = mem.lr_a_row0
        lr_b = mem.lr_b
        lr_b_col0 = mem.lr_b_col0
        lr_a_gen = mem.lr_a_gen
        lr_b_gen = mem.lr_b_gen
        make_perm_nodes_a = mem.make_perm_nodes_a
        emit_permute_a = mem.emit_permute_a
        set_next_gl_soffsets_from_k_idx = mem.set_next_gl_soffsets_from_k_idx
        set_next_gl_soffset_a_from_k_idx = mem.set_next_gl_soffset_a_from_k_idx
        set_next_gl_soffset_b_from_k_idx = mem.set_next_gl_soffset_b_from_k_idx
        gl_increments = mem.gl_increments
        gl_increments_a = mem.gl_increments_a
        gl_increments_b = mem.gl_increments_b
        swap_lds_write_addr = mem.swap_lds_write_addr
        swap_lds_addr = mem.swap_lds_addr
        stride_lds_elem_a = mem.stride_lds_elem_a
        stride_lds_elem_b = mem.stride_lds_elem_b
        num_gl_insts = mem.num_gl_insts
        gl_a = mem.gl_a
        gl_b = mem.gl_b
        lw_a = mem.lw_a
        lw_b = mem.lw_b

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

        from generator.scheduler import SchedulingPolicy
        is_cross_plr = bool(
            opt.plr
            and getattr(opt, "scheduling_policy", None)
            in (SchedulingPolicy.ROUNDROBIN, SchedulingPolicy.INTERLEAVED, SchedulingPolicy.DAG_PIPELINE, SchedulingPolicy.COLUMN_PIPELINE)
        )

        plr_buf_idx = 0
        if is_cross_plr:
            if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
                lr_b(0)
                lr_b(1)
            elif config.vector_ds_read:
                if getattr(config, "disperse_reads", False):
                    lr_a_row0(0)
                    lr_b_col0(0)
                else:
                    lr_a(0)
                    lr_b(0)
            else:
                for u in range(opt.plr):
                    if getattr(config, "disperse_reads", False) and opt.plr == 1:
                        lr_a_row0(plr_buf_idx)
                        lr_b_col0(plr_buf_idx)
                    else:
                        lr_a(plr_buf_idx)
                        lr_b(plr_buf_idx)
                    plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)

        num_gl_buffers = max(2, config.vmem_stage + 1)
        gl_insts_per_iter = {
            b: [[] for _ in range(config.num_unrolled_iters)]
            for b in range(num_gl_buffers)
        }
        tile_k_bytes = config.depth_k * datatype_size(config.a_type)
        if opt.level:
            for b in range(num_gl_buffers):
                if getattr(config, "direct_to_vgpr_a", False):
                    if not config.trans_a:
                        for u in range(config.num_unrolled_iters):
                            gl_insts_per_iter[b][u] = list(gl_a_nn_step_gen(u, u))
                    else:
                        gl_insts_per_iter[b][0] = []
                        gl_insts_per_iter[b][1] = list(gl_a_pair_gen(0, const_base=tile_k_bytes))
                        gl_insts_per_iter[b][2] = []
                        gl_insts_per_iter[b][3] = list(gl_a_pair_gen(1, const_base=tile_k_bytes))
                else:
                    gl_a_list = list(gl_a_gen(b))
                    gl_b_list = list(gl_b_gen(b))
                    all_gl = []
                    from itertools import zip_longest
                    for a_inst, b_inst in zip_longest(gl_a_list, gl_b_list):
                        if a_inst: all_gl.append(a_inst)
                        if b_inst: all_gl.append(b_inst)
                    num_gl_insts = len(all_gl)
                    max_issue_iters = config.num_unrolled_iters - opt.plr - 1
                    if max_issue_iters <= 0:
                        max_issue_iters = 1
                    num_target_iters = max(1, max_issue_iters // 2)
                    for idx, inst in enumerate(all_gl):
                        iter_idx = idx % num_target_iters
                        gl_insts_per_iter[b][iter_idx].append(inst)

        def mfma(k: int, u: Optional[int] = None):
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

        def make_col_premise_reads():
            nodes_a = []
            nodes_b = []
            if not getattr(config, "direct_to_vgpr_a", False) and getattr(config, "disperse_reads", False) and opt.plr == 1:
                offset_a = 0 if config.vector_ds_read else config.lds_offset_bytes[0]
                if len(vgprs.valu_a[0]) > 0:
                    j = 0
                    for i in range(1, len(vgprs.valu_a[0][j])):
                        row = vgprs.valu_a[0][j][i]
                        fn = make_lr_a_read(row, j, i, offset_a)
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
                        fn = make_lr_b_read(row, j, i, offset_b)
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

        def make_mfma_inst(row, k, j, i, u: Optional[int] = None, k_a: Optional[int] = None):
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


        def mfma_gen(k, u: Optional[int] = None):
            for j, col in enumerate(agprs.arpgs):
                for i, row in enumerate(col):
                    yield make_mfma_inst(row, k, j, i, u)

        from generator.scheduler import (
            InstructionNode,
            InstType,
            BufferToken,
            BufferTokenType,
            WaitcntTracker,
            ModuloPipelineScheduler,
            SchedulingPolicy,
        )
        dag_scheduler = ModuloPipelineScheduler(
            policy=opt.scheduling_policy,
            wave_tiling=config.wave_tiling,
        )

        def make_mfma_node_list(k: int, u: int, k_a: Optional[int] = None):
            nodes = []
            lat = 16 if (config.mfma[0] == 16 or config.a_type in (DataType.FP16, DataType.BF16, DataType.FP8, DataType.BF8, DataType.TF32, DataType.INT8)) else 32
            sub_idx = 2 if (config.vector_ds_read and u % 2 == 1) else 0
            actual_k_a = k if k_a is None else k_a
            for j, col in enumerate(agprs.arpgs):
                for i, row in enumerate(col):
                    fn = make_mfma_inst(row, k, j, i, u, k_a=actual_k_a)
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

        def make_lr_nodes_a(k: int, u: int, g_buf: int):
            if getattr(config, "direct_to_vgpr_a", False):
                return []
            nodes = []
            for j, col in enumerate(vgprs.valu_a[k]):
                for i, row in enumerate(col):
                    fn = make_lr_a_read(row, j, i, mem.unrolled_lr_offset_a)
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
                mem.unrolled_lr_offset_a += 2 * step_k_bytes_a
            elif not config.trans_a:
                mem.unrolled_lr_offset_a += (
                    config.mfma[3]
                    * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                    * datatype_size(config.a_type)
                )
            else:
                mem.unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)
            return nodes

        def make_lr_nodes_b(k: int, u: int, g_buf: int, lds_buf_idx: Optional[int] = None, sub_half: Optional[int] = None):
            nodes = []
            if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds and lds_buf_idx is not None:
                buf_offset = lds_buf_idx * config.lds_swap_offset_bytes
                if getattr(config, "ds_read_b128", False):
                    curr_offset = buf_offset + (2 * step_k_bytes_b if k == 1 else 0)
                else:
                    curr_offset = buf_offset + mem.unrolled_lr_offset_b
            else:
                curr_offset = mem.unrolled_lr_offset_b

            for j, col in enumerate(vgprs.valu_b[k]):
                for i, row in enumerate(col):
                    fn = make_lr_b_read(row, j, i, curr_offset, sub_half=sub_half)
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
                mem.unrolled_lr_offset_b += 2 * step_k_bytes_b
            elif not config.trans_b:
                mem.unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
            else:
                mem.unrolled_lr_offset_b += (
                    config.mfma[3]
                    * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                    * datatype_size(config.b_type)
                )
            return nodes

        def emit_dtva_last_loop(comp_base: int, lds_buf_idx: int = 0):
            if getattr(config, "ds_read_b128", False):
                mem.unrolled_lr_offset_b = 2 * step_k_bytes_b if config.vector_ds_read else 0
            else:
                mem.unrolled_lr_offset_b = 64
            context.comment(f"DTVA last loop (comp_base={comp_base}, lds_buf_idx={lds_buf_idx})")
            context.s_waitcnt(vmcnt=0, lgkmcnt=0)
            loop_tracker = WaitcntTracker()
            for u in range(config.num_unrolled_iters):
                perm_nodes = make_perm_nodes_a(comp_base + u) if not config.trans_a else []
                if getattr(config, "ds_read_b128", False):
                    mfma_buf_idx = (u // 2) % 2
                else:
                    mfma_buf_idx = u
                k_a = comp_base + (u // 2)
                mfma_nodes = make_mfma_node_list(mfma_buf_idx, u, k_a=k_a)
                lr_nodes_b = []
                if getattr(config, "ds_read_b128", False):
                    lds_buf = lds_buf_idx if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                    if getattr(config, "split_lds_read_b64", False):
                        if u == 0:
                            lr_nodes_b = make_lr_nodes_b(0, u, 0, lds_buf_idx=lds_buf, sub_half=1)
                        elif u == 1:
                            lr_nodes_b = make_lr_nodes_b(1, u, 0, lds_buf_idx=lds_buf, sub_half=0)
                        elif u == 2:
                            lr_nodes_b = make_lr_nodes_b(1, u, 0, lds_buf_idx=lds_buf, sub_half=1)
                    elif u == 1:
                        lr_nodes_b = make_lr_nodes_b(1, u, 0, lds_buf_idx=lds_buf)
                else:
                    if u == 0:
                        lr_nodes_b = make_lr_nodes_b(2, u, 0)
                    elif u == 1:
                        lr_nodes_b = make_lr_nodes_b(3, u, 0)
                col_premise_reads_a, col_premise_reads_b = make_col_premise_reads() if u == 0 else ([], [])
                dag_scheduler.schedule_loop_step(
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

        def generate_loop_iteration(lw_buf_idx: int, gl_buf_idx: int, jump_target: str = None, vmcnt_wait: Optional[int] = None, iter_k: int = 0):
            nonlocal plr_buf_idx
            context.comment(f"--- Loop Iteration (lw_buf_idx = {lw_buf_idx}, gl_buf_idx = {gl_buf_idx}) ---")
            if not is_cross_plr:
                mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                    (0, 0) if config.vector_ds_read else config.lds_offset_bytes
                )
                plr_buf_idx = 0
                for u in range(opt.plr):
                    lr_a(plr_buf_idx)
                    lr_b(plr_buf_idx)
                    plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)

            if opt.level:
                from generator.scheduler import SchedulingPolicy
                if opt.scheduling_policy == SchedulingPolicy.ROUNDROBIN:
                    for u in range(config.num_unrolled_iters):
                        next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                        mfma_iter = mfma_gen(u % (opt.plr + 1))
                        if u + opt.plr < config.num_unrolled_iters:
                            context.s_waitcnt(lgkmcnt=0)
                            gl_iter = iter(gl_insts_per_iter[gl_buf_idx][u])
                            for inst in roundrobin(
                                lr_a_gen(plr_buf_idx),
                                lr_b_gen(plr_buf_idx),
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
                                actual_vmcnt = vmcnt_wait if vmcnt_wait is not None else num_gl_insts
                                context.s_waitcnt(vmcnt=actual_vmcnt)
                                for inst in roundrobin(
                                    lw_a_gen(lw_buf_idx),
                                    lw_b_gen(lw_buf_idx),
                                    mfma_iter,
                                ):
                                    if inst:
                                        inst()
                            else:
                                context.s_waitcnt(lgkmcnt=0)
                                for inst in mfma_iter:
                                    if inst:
                                        inst()
                        plr_buf_idx = next_plr_buf_idx
                    swap_lds_addr()
                    context.s_waitcnt(lgkmcnt=0)
                    context.s_barrier()
                    if is_cross_plr:
                        mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                            (0, 0) if config.vector_ds_read else config.lds_offset_bytes
                        )
                        plr_buf_idx = 0
                        for u in range(opt.plr):
                            lr_a(plr_buf_idx)
                            lr_b(plr_buf_idx)
                            plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                else:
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
                                perm_nodes = make_perm_nodes_a(a_comp_base + u)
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
                                    if dag_scheduler.policy != SchedulingPolicy.COLUMN_PIPELINE:
                                        context.s_waitcnt(vmcnt=step_wait)
                                        loop_tracker.record_waitcnt(vmcnt=step_wait)
                                    else:
                                        vmcnt_wait_val = step_wait

                            if (u == 2 or u == 0) and dag_scheduler.policy != SchedulingPolicy.COLUMN_PIPELINE:
                                context.s_waitcnt(lgkmcnt=0)
                                loop_tracker.record_waitcnt(lgkmcnt=0)

                            if getattr(config, "ds_read_b128", False):
                                mfma_buf_idx = (u // 2) % 2
                            else:
                                mfma_buf_idx = u
                            k_a = a_comp_base + (u // 2)
                            mfma_nodes = make_mfma_node_list(mfma_buf_idx, u, k_a=k_a)

                            lr_nodes_b = []
                            if getattr(config, "ds_read_b128", False):
                                if getattr(config, "split_lds_read_b64", False):
                                    lds_buf_curr = (iter_k % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                                    lds_buf_next = ((iter_k + 1) % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                                    if u == 0:
                                        lr_nodes_b = make_lr_nodes_b(0, u, lw_buf_idx, lds_buf_idx=lds_buf_curr, sub_half=1)
                                    elif u == 1:
                                        lr_nodes_b = make_lr_nodes_b(1, u, lw_buf_idx, lds_buf_idx=lds_buf_curr, sub_half=0)
                                    elif u == 2:
                                        lr_nodes_b = make_lr_nodes_b(1, u, lw_buf_idx, lds_buf_idx=lds_buf_curr, sub_half=1)
                                    elif u == 3:
                                        lr_nodes_b = make_lr_nodes_b(0, u, lw_buf_idx, lds_buf_idx=lds_buf_next, sub_half=0)
                                else:
                                    if u == 1:
                                        lds_buf = (iter_k % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                                        lr_nodes_b = make_lr_nodes_b(1, u, lw_buf_idx, lds_buf_idx=lds_buf)
                                    elif u == 3:
                                        lds_buf = ((iter_k + 1) % 2) if (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds) else None
                                        lr_nodes_b = make_lr_nodes_b(0, u, lw_buf_idx, lds_buf_idx=lds_buf)
                            else:
                                if u == 0:
                                    lr_nodes_b = make_lr_nodes_b(2, u, lw_buf_idx)
                                elif u == 1:
                                    lr_nodes_b = make_lr_nodes_b(3, u, lw_buf_idx)
                                elif u == 3:
                                    lr_nodes_b = make_lr_nodes_b(0, u, lw_buf_idx) + make_lr_nodes_b(1, u, lw_buf_idx)

                            if not config.trans_a:
                                if u == 0:
                                    gl_a_insts = list(gl_a_nn_step_gen(a_load_base + 0, 0)) + list(gl_a_nn_step_gen(a_load_base + 1, 1))
                                elif u == 1:
                                    gl_a_insts = list(gl_a_nn_step_gen(a_load_base + 2, 2)) + list(gl_a_nn_step_gen(a_load_base + 3, 3))
                                else:
                                    gl_a_insts = []
                            else:
                                if getattr(config, "dtva_pgr2", False):
                                    tile_k_bytes = config.depth_k * datatype_size(config.a_type)
                                    if not config.single_buffer_lds and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False):
                                        wt0 = config.wave_tiling[0]
                                        half_rows = wt0 // 2
                                        if u == 0:
                                            gl_a_insts = []
                                            for r in range(half_rows):
                                                gl_a_insts.extend(gl_a_chunk_gen(a_load_base + 0, 0, r, 1, const_base=0))
                                                gl_a_insts.extend(gl_a_chunk_gen(a_load_base + 1, 1, r, 1, const_base=0))
                                        elif u == 1:
                                            gl_a_insts = []
                                            for r in range(half_rows, wt0):
                                                gl_a_insts.extend(gl_a_chunk_gen(a_load_base + 0, 0, r, 1, const_base=0))
                                                gl_a_insts.extend(gl_a_chunk_gen(a_load_base + 1, 1, r, 1, const_base=0))
                                        else:
                                            gl_a_insts = []
                                    elif u == 0:
                                        # Issue next tile's pair 1 into the other buffer's second slot (retired at u=3 of prev iter)
                                        gl_a_insts = list(gl_a_pair_gen(1, const_base=0, target_buf_idx=a_load_base + 1))
                                    elif u == 2:
                                        # Issue next-next tile's pair 0 into current buffer's first slot (retired at u=1 of curr iter)
                                        gl_a_insts = list(gl_a_pair_gen(0, const_base=tile_k_bytes, target_buf_idx=a_comp_base + 0))
                                    else:
                                        gl_a_insts = []
                                else:
                                    if u == 0:
                                        gl_a_insts = list(gl_a_pair_gen(0, const_base=0, target_buf_idx=a_load_base + 0))
                                    elif u == 1:
                                        gl_a_insts = list(gl_a_pair_gen(1, const_base=0, target_buf_idx=a_load_base + 1))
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
                                    for inst_fn, row, vdata, g, d in lw_b_write_nodes_gen(lw_buf_idx, lds_buf_idx=lds_w_buf)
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
                                    for inst_fn, vdata, g in reload_b_nodes_gen(lw_buf_idx)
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
                                    vmcnt_wait_val = config.wave_tiling[0] + len(list(gl_b_gen(0)))

                            col_premise_reads_a, col_premise_reads_b = make_col_premise_reads() if u == 0 else ([], [])
                            dag_scheduler.schedule_loop_step(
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
                                    set_next_gl_soffset_b_from_k_idx(offset_k)
                                else:
                                    gl_increments_b()

                            if u == 2:
                                context.s_waitcnt(lgkmcnt=0)
                                loop_tracker.record_waitcnt(lgkmcnt=0)
                                context.s_barrier()
                                if not (getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds):
                                    swap_lds_addr()
                                    mem.unrolled_lr_offset_b = 0
                    else:
                        if is_cross_plr:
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
                            next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                            mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                            mfma_nodes = make_mfma_node_list(mfma_buf_idx, u)
                            col_premise_reads_a, col_premise_reads_b = make_col_premise_reads() if u == 0 else ([], [])

                            if u + opt.plr < config.num_unrolled_iters:
                                if config.vector_ds_read:
                                    if u % 2 == 1:
                                        next_pair_buf = ((u + 1) // 2) % 2
                                        lr_nodes_a = make_lr_nodes_a(next_pair_buf, u, lw_buf_idx)
                                        lr_nodes_b = make_lr_nodes_b(next_pair_buf, u, lw_buf_idx)
                                    else:
                                        lr_nodes_a = []
                                        lr_nodes_b = []
                                else:
                                    lr_nodes_a = make_lr_nodes_a(plr_buf_idx, u, lw_buf_idx)
                                    lr_nodes_b = make_lr_nodes_b(plr_buf_idx, u, lw_buf_idx)
                                gl_nodes = [
                                    InstructionNode(
                                        inst_type=InstType.VMEM_LOAD,
                                        emit_fn=inst,
                                        latency=300,
                                        produced_tokens=[BufferToken(BufferTokenType.VMEM_VGPR, slot_id=gl_buf_idx, version=u)],
                                        desc=f"gl_u{u}",
                                        is_post_mfma=getattr(inst, "is_post_mfma", False),
                                    )
                                    for inst in gl_insts_per_iter[gl_buf_idx][u]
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
                                        for inst_fn, row, vdata, g, d in lw_b_write_nodes_gen(0)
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
                                        for inst_fn, vdata, g in reload_b_nodes_gen(0)
                                    ]
                                    vmcnt_wait_val = len(list(gl_a_pair_gen(0)))

                                dag_scheduler.schedule_loop_step(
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
                                        for inst in lw_a_gen(lw_buf_idx)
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
                                        for inst in lw_b_gen(lw_buf_idx)
                                    ]
                                    gl_nodes = []
                                    actual_vmcnt = vmcnt_wait if vmcnt_wait is not None else num_gl_insts
                                    dag_scheduler.schedule_loop_step(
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
                            plr_buf_idx = next_plr_buf_idx
                        if not getattr(config, "direct_to_vgpr_a", False):
                            swap_lds_addr()
                            context.s_waitcnt(lgkmcnt=0)
                            context.s_barrier()
                            if is_cross_plr:
                                mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                                    (0, 0) if config.vector_ds_read else config.lds_offset_bytes
                                )
                                if config.vector_ds_read:
                                    if getattr(config, "disperse_reads", False):
                                        lr_a_row0(0)
                                        lr_b_col0(0)
                                    else:
                                        lr_a(0)
                                        lr_b(0)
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
                                    plr_buf_idx = 0
                                    for u in range(opt.plr):
                                        if getattr(config, "disperse_reads", False) and opt.plr == 1:
                                            lr_a_row0(plr_buf_idx)
                                            lr_b_col0(plr_buf_idx)
                                        else:
                                            lr_a(plr_buf_idx)
                                            lr_b(plr_buf_idx)
                                        for j, col in enumerate(vgprs.valu_a[plr_buf_idx]):
                                            for i, row in enumerate(col):
                                                if getattr(config, "disperse_reads", False) and opt.plr == 1 and i > 0:
                                                    continue
                                                dst = Vgpr(row) if config.num_bytes_per_ds_read[0] == 4 else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
                                                loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"cross_lr_a_{plr_buf_idx}"))
                                        for j, col in enumerate(vgprs.valu_b[plr_buf_idx]):
                                            if getattr(config, "disperse_reads", False) and opt.plr == 1 and j > 0:
                                                continue
                                            for i, row in enumerate(col):
                                                dst = Vgpr(row) if config.num_bytes_per_ds_read[1] == 4 else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
                                                loop_tracker.record_issue(InstructionNode(InstType.LDS_READ, lambda: None, latency=40, def_regs=[dst], desc=f"cross_lr_b_{plr_buf_idx}"))
                                        plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
            elif opt.plr:
                for u in range(config.num_unrolled_iters):
                    next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                    if u + opt.plr < config.num_unrolled_iters:
                        lr_a(plr_buf_idx)
                        lr_b(plr_buf_idx)
                        context.s_waitcnt(lgkmcnt=opt.plr * (config.wave_tiling[0] + config.wave_tiling[1]))
                    else:
                        context.s_waitcnt(lgkmcnt=0)
                    mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                    mfma(mfma_buf_idx, u)
                    plr_buf_idx = next_plr_buf_idx
            else:
                for u in range(config.num_unrolled_iters):
                    lr_a(plr_buf_idx)
                    lr_b(plr_buf_idx)
                    context.s_waitcnt(lgkmcnt=0)
                    mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                    mfma(mfma_buf_idx, u)
                    next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                    plr_buf_idx = next_plr_buf_idx

            if opt.level == 0:
                gl_a(gl_buf_idx)
                gl_b(gl_buf_idx)
                context.comment("ds write")
                context.s_waitcnt(vmcnt=0)
                lw_a(lw_buf_idx)
                lw_b(lw_buf_idx)
                context.comment("swap lds")
                swap_lds_addr()
                context.comment("wait for ds writes")
                context.s_waitcnt(lgkmcnt=0)
                context.s_barrier()

            with alloc_tmp_sgpr(1) as stmp:
                context.s_add_i32(Sgpr(sgprs.k_idx), Sgpr(sgprs.k_idx), config.depth_k)

                if getattr(config, "direct_to_vgpr_a", False):
                    if opt.map_k_idx:
                        set_next_gl_soffset_a_from_k_idx(1 * config.depth_k)
                    else:
                        gl_increments_a()
                elif opt.map_k_idx:
                    set_next_gl_soffsets_from_k_idx(2 * config.depth_k)
                else:
                    gl_increments()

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

        if getattr(config, "direct_to_vgpr_a", False):
            context.label(lbl("outer_loop"))
            lw_idx_1 = 0 if config.single_buffer_lds else 1
            generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=0, iter_k=0)
            generate_loop_iteration(lw_buf_idx=lw_idx_1, gl_buf_idx=1, jump_target=lbl("outer_loop"), iter_k=1)

            context.label(lbl("prefetch_last_loop_1"))
            emit_dtva_last_loop(comp_base=0, lds_buf_idx=0)
            context.s_branch(lbl("end_last_loop"))

            context.label(lbl("prefetch_last_loop_0"))
            base_0 = 4 if not config.trans_a else 2
            emit_dtva_last_loop(comp_base=base_0, lds_buf_idx=1)

            context.s_branch(lbl("end_last_loop"))
        elif config.single_buffer_lds and config.vmem_stage >= 2:
            context.label(lbl("outer_loop"))
            generate_loop_iteration(lw_buf_idx=1, gl_buf_idx=0, vmcnt_wait=2 * num_gl_insts)
            generate_loop_iteration(lw_buf_idx=2, gl_buf_idx=1, vmcnt_wait=2 * num_gl_insts)
            generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=2, vmcnt_wait=2 * num_gl_insts, jump_target=lbl("outer_loop"))
        else:
            start_buf_idx = config.vmem_stage % 2
            if start_buf_idx == 0:
                context.label(lbl("outer_loop"))
                generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=1)
                generate_loop_iteration(lw_buf_idx=1, gl_buf_idx=0, jump_target=lbl("outer_loop"))
            else:
                context.label(lbl("outer_loop"))
                generate_loop_iteration(lw_buf_idx=1, gl_buf_idx=0)
                generate_loop_iteration(lw_buf_idx=0, gl_buf_idx=1, jump_target=lbl("outer_loop"))
        if not getattr(config, "direct_to_vgpr_a", False):
            context.label(lbl("prefetch_last_loop"))
            context.comment("prefetch last loop")

        if not is_cross_plr:
            mem.unrolled_lr_offset_a, mem.unrolled_lr_offset_b = (
                (0, 0) if config.vector_ds_read else config.lds_offset_bytes
            )
            plr_buf_idx = 0
            if config.vector_ds_read:
                lr_a(0)
                lr_b(0)
            else:
                for u in range(opt.plr):
                    lr_a(plr_buf_idx)
                    lr_b(plr_buf_idx)
                    plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)

        if opt.level:
            from generator.scheduler import SchedulingPolicy
            if opt.scheduling_policy == SchedulingPolicy.ROUNDROBIN:
                for u in range(config.num_unrolled_iters):
                    context.s_waitcnt(lgkmcnt=0)
                    next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                    mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                    mfma_iter = mfma_gen(mfma_buf_idx, u)
                    if u + opt.plr < config.num_unrolled_iters:
                        if config.vector_ds_read:
                            if u % 2 == 1:
                                next_pair_buf = ((u + 1) // 2) % 2
                                for inst in roundrobin(
                                    lr_a_gen(next_pair_buf),
                                    lr_b_gen(next_pair_buf),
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
                                lr_a_gen(plr_buf_idx),
                                lr_b_gen(plr_buf_idx),
                                mfma_iter,
                            ):
                                if inst:
                                    inst()
                    else:
                        for inst in mfma_iter:
                            if inst:
                                inst()
                    plr_buf_idx = next_plr_buf_idx
            else:
                from generator.scheduler import (
                    InstructionNode,
                    InstType,
                    BufferToken,
                    BufferTokenType,
                    WaitcntTracker,
                    ModuloPipelineScheduler,
                )
                dag_scheduler = ModuloPipelineScheduler(
                    policy=opt.scheduling_policy,
                    wave_tiling=config.wave_tiling,
                )
                loop_tracker = WaitcntTracker()
                for u in range(config.num_unrolled_iters):
                    context.s_waitcnt(lgkmcnt=0)
                    next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                    mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                    mfma_iter = list(mfma_gen(mfma_buf_idx, u))
                    mfma_nodes = [
                        InstructionNode(
                            inst_type=InstType.MFMA_COMPUTE,
                            emit_fn=inst,
                            latency=16 if config.mfma[0] == 16 else 32,
                            desc=f"mfma_u{u}",
                        )
                        for inst in mfma_iter
                    ]
                    col_premise_reads_a, col_premise_reads_b = make_col_premise_reads() if u == 0 else ([], [])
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
                                    for inst in lr_a_gen(next_pair_buf)
                                ]
                                lr_nodes_b = [
                                    InstructionNode(
                                        inst_type=InstType.LDS_READ,
                                        emit_fn=inst,
                                        latency=40,
                                        consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=0, version=u)],
                                        desc=f"lr_b_u{u}",
                                    )
                                    for inst in lr_b_gen(next_pair_buf)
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
                                for inst in lr_a_gen(plr_buf_idx)
                            ]
                            lr_nodes_b = [
                                InstructionNode(
                                    inst_type=InstType.LDS_READ,
                                    emit_fn=inst,
                                    latency=40,
                                    consumed_tokens=[BufferToken(BufferTokenType.LDS_PARTITION, slot_id=0, version=u)],
                                    desc=f"lr_b_u{u}",
                                )
                                for inst in lr_b_gen(plr_buf_idx)
                            ]
                        gl_nodes = []
                        dag_scheduler.schedule_loop_step(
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
                    plr_buf_idx = next_plr_buf_idx
        elif opt.plr:
            for u in range(config.num_unrolled_iters):
                context.s_waitcnt(lgkmcnt=0)
                mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                mfma(mfma_buf_idx, u)
                next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                if u + opt.plr < config.num_unrolled_iters:
                    if config.vector_ds_read:
                        if u % 2 == 1:
                            next_pair_buf = ((u + 1) // 2) % 2
                            lr_a(next_pair_buf)
                            lr_b(next_pair_buf)
                    else:
                        lr_a(plr_buf_idx)
                        lr_b(plr_buf_idx)
                plr_buf_idx = next_plr_buf_idx
        else:
            for u in range(config.num_unrolled_iters):
                lr_a(plr_buf_idx)
                lr_b(plr_buf_idx)
                context.s_waitcnt(lgkmcnt=0)
                mfma_buf_idx = ((u // 2) % 2) if config.vector_ds_read else (u % (opt.plr + 1))
                mfma(mfma_buf_idx, u)
                next_plr_buf_idx = (plr_buf_idx + 1) % (opt.plr + 1)
                plr_buf_idx = next_plr_buf_idx
        if getattr(config, "direct_to_vgpr_a", False):
            context.label(lbl("end_last_loop"))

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

        emit_epilogue(
            context=context,
            config=config,
            opt=opt,
            arch=arch,
            sgprs=sgprs,
            vgprs=vgprs,
            agprs=agprs,
            gw_offset_d=gw_offset_d,
            gl_offset_c=gl_offset_c,
            alloc_tmp_sgpr=alloc_tmp_sgpr,
            lbl=lbl,
        )
        return context.materialize()

    def body():
        return f"""
.globl {name}
.p2align 8
.type {name},@function
{name}:
{implementation(config)}
.L{name}_end:
    .size {name}, .L{name}_end - {name}
"""

    body_str = body()
    meta.sgpr_count = context.sgpr_counter
    meta.vgpr_count = context.vgpr_counter
    meta.agpr_count = context.agpr_counter

    if generate_parts:
        return body_str, meta.ro_data(), meta

    context.content.write(header())
    context.content.write(body_str)
    context.content.write(meta.ro_data())
    context.content.write(str(meta))
    return context.content.getvalue()


def generate_bundle_assembly(
    arch: str,
    kernel_parts: List[Tuple[str, str, FunctionMeta]],
) -> str:
    parts = [
        f'.amdgcn_target "amdgcn-amd-amdhsa--{arch}"\n.text\n'
    ]
    for body_str, _, _ in kernel_parts:
        parts.append(body_str)
    for _, rodata_str, _ in kernel_parts:
        parts.append(rodata_str)
    multi_meta = MultiKernelMeta([meta for _, _, meta in kernel_parts])
    parts.append(str(multi_meta))
    return "\n".join(parts)


def compile_bundle(
    bundle_name: str,
    bundle_asm: str,
    arch: str,
    output_folder: str,
    configs: Dict[str, GemmSolutionConfig],
    dispatch: Optional[Dict[str, str]] = None,
) -> int:
    import os
    os.makedirs(output_folder, exist_ok=True)
    asm_file = f"{output_folder}/{bundle_name}.s"
    obj_file = f"{output_folder}/{bundle_name}.o"
    co_file = f"{output_folder}/{bundle_name}.co"
    toml_file = f"{output_folder}/{bundle_name}.toml"

    with open(asm_file, "w") as f:
        f.write(bundle_asm)
        f.flush()
        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-x",
                "assembler",
                "-target",
                "amdgcn-amd-amdhsa",
                "-mcode-object-version=4",
                f"-mcpu={arch}",
                "-mwavefrontsize64",
                "-c",
                "-g",
                f.name,
                "-o",
                obj_file,
            ]
        )
        if ret.returncode != 0:
            return ret.returncode

        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-target",
                "amdgcn-amd-amdhsa",
                obj_file,
                "-o",
                co_file,
            ]
        )
        if ret.returncode != 0:
            return ret.returncode

    toml_dict = {
        "kernels": {name: cfg.to_dict() for name, cfg in configs.items()}
    }
    if dispatch:
        toml_dict["dispatch"] = dict(dispatch)
    with open(toml_file, "wb") as f:
        tomli_w.dump(toml_dict, f)

    return 0


def compile(kern_name: str, kern_str: str, arch: str, output_folder: str, gemm_config: GemmSolutionConfig):
    import os
    os.makedirs(output_folder, exist_ok=True)
    with open(f"{output_folder}/{kern_name}.s", "w") as f:
        f.write(kern_str)
        f.flush()
        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-x",
                "assembler",
                "-target",
                "amdgcn-amd-amdhsa",
                "-mcode-object-version=4",
                f"-mcpu={arch}",
                "-mwavefrontsize64",
                "-c",
                "-g",
                f.name,
                "-o",
                f"{output_folder}/{kern_name}.o",
            ]
        )
        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-target",
                "amdgcn-amd-amdhsa",
                f"{output_folder}/{kern_name}.o",
                "-o",
                f"{output_folder}/{kern_name}.co",
            ]
        )

    config_dict = gemm_config.to_dict()
    config_dict["name"] = kern_name
    config_dict["kernels"] = {kern_name: gemm_config.to_dict()}
    with open(f"{output_folder}/{kern_name}.toml", "wb") as f:
        tomli_w.dump(config_dict, f)

    return ret.returncode

if __name__ == "__main__":
    gemm_config = GemmSolutionConfig(
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        # (16, 16, 1, 4),
        (32, 32, 1, 2),
        (2, 2),
        (4, 2),
        16,
        False,
        False,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument(dest="output_folder", action="store", type=str, help="Output folder")
    ap.add_argument(
        "--arch", dest="arch", action="store", choices=["gfx90a", "gfx90a:xnack-", "gfx942"]
    )
    args = ap.parse_args()

    arch = args.arch
    output_folder = args.output_folder

    opt = GemmOptimizations(1)
    opt.plr = 1
    asm_str = gemm(
        None,
        "generated_gemm",
        arch,
        gemm_config,
        opt,
        [
            FunctionArgument("global_buffer", "a", None, 8),
            FunctionArgument("global_buffer", "b", None, 8),
            FunctionArgument("global_buffer", "c", None, 8),
            FunctionArgument("global_buffer", "d", None, 8),
            FunctionArgument("by_value", "m", None, 4),
            FunctionArgument("by_value", "n", None, 4),
            FunctionArgument("by_value", "k", None, 4),
            FunctionArgument("by_value", "lda", None, 4),
            FunctionArgument("by_value", "ldb", None, 4),
            FunctionArgument("by_value", "ldc", None, 4),
            FunctionArgument("by_value", "ldd", None, 4),
            FunctionArgument("by_value", "alpha", None, 4),
            FunctionArgument("by_value", "beta", None, 4),
            FunctionArgument("by_value", "numWorkgroupX", None, 4),
            FunctionArgument("by_value", "numWorkgroupY", None, 4),
        ],
    )

    compile("generated_gemm", asm_str, arch, output_folder, gemm_config)
