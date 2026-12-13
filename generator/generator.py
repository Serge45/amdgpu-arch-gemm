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

    @dataclass
    class SgprAlloc:
        srd_a: int
        srd_b: int
        srd_c: int
        srd_d: int
        kern_args_addr: int
        wg_id_x: int
        wg_id_y: int
        m: int
        n: int
        k: int
        k_idx: int
        row_idx: int
        col_idx: int
        gl_offset_a: int
        gl_offset_b: int
        stride_a_0: int
        stride_a_1: int
        stride_b_0: int
        stride_b_1: int
        stride_c_0: int
        stride_c_1: int
        stride_d_0: int
        stride_d_1: int
        alpha: int
        beta: int
        lds_start_addr: int
        mapped_k_idx: int
        lds_read_ptr: int
        lds_write_ptr: int
        lds_read_diff: int
        lds_write_diff: int
        kern_args: int
        map_k_offset: int
        stride_a_1_bytes: int
        gl_offset_a_base: int
        gl_offset_b_base: int
        s_perm_lo: int
        s_perm_hi: int
        end: int

    @dataclass
    class VgprAlloc:
        t_id: int
        gl_offset_a: List[List[int]]
        gl_offset_b: List[List[int]]
        gl_offset_c: List[List[int]]
        gl_offset_d: List[List[int]]
        t_row: int
        t_col: int
        gl_data_a: List[List[List[int]]]
        gl_data_b: List[List[List[int]]]
        lw_addr_a: List[List[int]]
        lw_addr_b: List[List[int]]
        lr_addr_a: List[List[int]]
        lr_addr_b: List[List[int]]
        valu_a: List[List[List[int]]]
        valu_b: List[List[List[int]]]
        valu_c: List[List[int]]
        valu_d: List[List[int]]
        valu_acc: List[List[int]]
        w_id: int
        w_row: int
        w_col: int
        wt_id: int
        v_perm_a: Optional[List[List[int]]] = None

    @dataclass
    class AgprAlloc:
        num_reg_per_thread: int
        num_reg_contiguous: int
        arpgs: List[List[List[int]]]

    def sgpr_alloc():
        # TODO: need clearer way to avoid overlapping
        end_arg = 36 + meta.argument_num_sgpr
        return SgprAlloc(
            srd_a=4,
            srd_b=8,
            srd_c=4,
            srd_d=8,
            kern_args_addr=0,
            wg_id_x=2,
            wg_id_y=3,
            m=12,
            n=13,
            k=14,
            k_idx=15,
            row_idx=16,
            col_idx=17,
            gl_offset_a=18,
            gl_offset_b=19,
            stride_a_0=20,
            stride_a_1=21,
            stride_b_0=22,
            stride_b_1=23,
            stride_c_0=24,
            stride_c_1=25,
            stride_d_0=26,
            stride_d_1=27,
            alpha=28,
            beta=29,
            lds_start_addr=30,
            mapped_k_idx = 32,
            lds_read_ptr=31,
            lds_write_ptr=33,
            lds_read_diff=34,
            lds_write_diff=35,
            kern_args=36,
            map_k_offset=end_arg,
            stride_a_1_bytes=end_arg + 1,
            gl_offset_a_base=end_arg + 2,
            gl_offset_b_base=end_arg + 3,
            s_perm_lo=end_arg + 4,
            s_perm_hi=end_arg + 5,
            end=end_arg + 6,
        )

    def vgpr_alloc(opt: GemmOptimizations):
        mt0, mt1 = config.tile_size
        depth_k = config.depth_k
        num_workitems = config.num_workitems

        vgpr_counter = 0
        t_id = 0
        vgpr_counter += 1
        w_id = vgpr_counter
        vgpr_counter += 1
        w_row = vgpr_counter
        vgpr_counter += 1
        w_col = vgpr_counter
        vgpr_counter += 1
        t_row = vgpr_counter
        vgpr_counter += 1
        t_col = vgpr_counter
        vgpr_counter += 1
        wt_id = vgpr_counter
        vgpr_counter += 1

        if vgpr_counter % 2:
            vgpr_counter += 1

        mac_vgpr_start = vgpr_counter

        glvw_bytes_a, glvw_bytes_b = config.num_bytes_per_buffer_load
        dim0_a = depth_k if config.trans_a else mt0
        dim1_a = mt0 if config.trans_a else depth_k
        dim0_b = mt1 if config.trans_b else depth_k
        dim1_b = depth_k if config.trans_b else mt1

        num_loads_a_0 = max(
            (dim0_a * datatype_size(config.a_type)) // (glvw_bytes_a * num_workitems), 1
        )
        num_loads_a_1 = dim1_a // (
            num_workitems // ((dim0_a * datatype_size(config.a_type)) // glvw_bytes_a)
        )
        num_loads_b_0 = max(
            (dim0_b * datatype_size(config.b_type)) // (glvw_bytes_b * num_workitems),
            1,
        )
        num_loads_b_1 = dim1_b // (
            num_workitems // ((dim0_b * datatype_size(config.b_type)) // glvw_bytes_b)
        )
        assert (num_loads_a_0, num_loads_a_1) != (0, 0)
        assert (num_loads_b_0, num_loads_b_1) != (0, 0)
        # print(f"num_lods_a: {(num_loads_a_0, num_loads_a_1)}")
        # print(f"num_lods_b: {(num_loads_b_0, num_loads_b_1)}")

        def gl_read_data(num_loads_0, num_loads_1, vw_num_vgpr, single_set=False):
            nonlocal vgpr_counter
            gl_datas = []

            for j in range(num_loads_1):
                indices = []
                for i in range(num_loads_0):
                    vgpr_base = vgpr_counter + vw_num_vgpr * (i + j * num_loads_0) if not single_set else vgpr_counter
                    indices.append(vgpr_base)
                gl_datas.append(indices)

            if single_set:
                vgpr_counter += vw_num_vgpr
            else:
                vgpr_counter += vw_num_vgpr * num_loads_0 * num_loads_1
            return gl_datas

        # Multi-buffer gl_data_a and gl_data_b (2 for vmem_stage=1, 3 for vmem_stage>=2)
        num_gl_buffers = max(2, config.vmem_stage + 1)
        if getattr(config, "direct_to_vgpr_a", False):
            gl_data_a = [[] for _ in range(num_gl_buffers)]
            num_gl_offsets_a = 16 if not config.trans_a else config.wave_tiling[0]
            gl_voffset_a = gl_read_data(num_gl_offsets_a, 1, 1)
            lw_voffset_a = []
            lr_addr_a = []
        else:
            gl_data_a = []
            for _ in range(num_gl_buffers):
                if (glvw_num_vgpr_a := (glvw_bytes_a // 4)) > 1:
                    vgpr_counter = (vgpr_counter + 1) // 2 * 2
                gl_data_a.append(gl_read_data(num_loads_a_0, num_loads_a_1, glvw_num_vgpr_a))
            gl_voffset_a = gl_read_data(num_loads_a_0, num_loads_a_1, 1)
            lw_voffset_a = gl_read_data(num_loads_a_0, num_loads_a_1, 1)

        gl_data_b = []
        if getattr(config, "direct_to_vgpr_a", False):
            num_gl_b_buffers = 1 if config.single_buffer_lds else 2
        else:
            num_gl_b_buffers = num_gl_buffers
        for _ in range(num_gl_b_buffers):
            if (glvw_num_vgpr_b := (glvw_bytes_b // 4)) > 1:
                vgpr_counter = (vgpr_counter + 1) // 2 * 2
            gl_data_b.append(gl_read_data(num_loads_b_0, num_loads_b_1, glvw_num_vgpr_b))

        gl_voffset_b = gl_read_data(num_loads_b_0, num_loads_b_1, 1)
        if getattr(config, "direct_to_vgpr_a", False):
            lw_base_b = gl_read_data(1, 1, 1)[0][0]
            lw_voffset_b = [[lw_base_b] for _ in range(num_loads_b_1)]
        else:
            lw_voffset_b = gl_read_data(num_loads_b_0, num_loads_b_1, 1)

        if not getattr(config, "direct_to_vgpr_a", False):
            if getattr(config, "single_lds_base", False):
                base_addr_a = gl_read_data(1, 1, 1)[0][0]
                base_addr_b = gl_read_data(1, 1, 1)[0][0]
                lr_addr_a = [[base_addr_a for _ in range(config.wave_tiling[0])]]
                lr_addr_b = [[base_addr_b] for _ in range(config.wave_tiling[1])]
            else:
                lr_addr_a = gl_read_data(config.wave_tiling[0], 1, 1)
                lr_addr_b = gl_read_data(1, config.wave_tiling[1], 1)
        else:
            if getattr(config, "single_lds_base", False):
                base_addr_b = gl_read_data(1, 1, 1)[0][0]
                lr_addr_b = [[base_addr_b] for _ in range(config.wave_tiling[1])]
            else:
                lr_addr_b = gl_read_data(1, config.wave_tiling[1], 1)

        # print("ds read addr")
        # print(lr_addr_a)
        valu_num_vgpr_b = config.num_bytes_per_ds_read[1] // 4
        v_perm_a = None
        if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
            valu_num_vgpr_a = max(1, config.wave_tiling[0] // 2)
            num_valu_a_buffers = 8
            valu_a = []
            for _ in range(num_valu_a_buffers):
                if valu_num_vgpr_a >= 4:
                    vgpr_counter = (vgpr_counter + 3) // 4 * 4
                elif valu_num_vgpr_a > 1:
                    vgpr_counter = (vgpr_counter + 1) // 2 * 2
                valu_a.append(gl_read_data(4, 1, valu_num_vgpr_a))
            # Allocate v_perm_a for MFMAs along M
            v_perm_a = gl_read_data(config.wave_tiling[0], 1, 2)
        elif getattr(config, "direct_to_vgpr_a", False):
            valu_num_vgpr_a = 4
            num_valu_a_buffers = 4
            valu_a = []
            for _ in range(num_valu_a_buffers):
                vgpr_counter = (vgpr_counter + 3) // 4 * 4
                valu_a.append(gl_read_data(config.wave_tiling[0], 1, valu_num_vgpr_a))
        else:
            valu_num_vgpr_a = config.num_bytes_per_ds_read[0] // 4
            num_valu_a_buffers = opt.plr + 1
            valu_a = []
            for _ in range(num_valu_a_buffers):
                if valu_num_vgpr_a >= 4:
                    vgpr_counter = (vgpr_counter + 3) // 4 * 4
                elif valu_num_vgpr_a > 1:
                    vgpr_counter = (vgpr_counter + 1) // 2 * 2
                valu_a.append(gl_read_data(config.wave_tiling[0], 1, valu_num_vgpr_a))

        num_valu_b_buffers = 4 if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False) else (2 if config.vector_ds_read else (opt.plr + 1))
        valu_b = []
        for _ in range(num_valu_b_buffers):
            if valu_num_vgpr_b >= 4:
                vgpr_counter = (vgpr_counter + 3) // 4 * 4
            elif valu_num_vgpr_b > 1:
                vgpr_counter = (vgpr_counter + 1) // 2 * 2
            valu_b.append(gl_read_data(1, config.wave_tiling[1], valu_num_vgpr_b))

        # print("valu{a, b}")
        # print(valu_a)
        # print(valu_b)

        # release unused vgprs
        vgpr_counter = mac_vgpr_start

        #FIXME: not 4, should take MFMA instruction into consideration
        num_agpr_per_thread = config.mfma[0]*config.mfma[1]//config.wavefront_size
        single_set = (opt.gw > 0)
        valu_c = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], num_agpr_per_thread, single_set)
        valu_d = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], num_agpr_per_thread, single_set)

        # print("valu{c, d}")
        # print(valu_c)
        # print(valu_d)

        gl_voffset_c = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], 1, single_set)
        gw_voffset_d = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], 1, single_set)

        # print("voffset{c, d}")
        # print(gl_voffset_c)
        # print(gw_voffset_d)

        valu_acc = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], num_agpr_per_thread, single_set)

        return VgprAlloc(
            t_id=t_id,
            gl_offset_a=gl_voffset_a,
            gl_offset_b=gl_voffset_b,
            gl_offset_c=gl_voffset_c,
            gl_offset_d=gw_voffset_d,
            t_row=t_row,
            t_col=t_col,
            gl_data_a=gl_data_a,
            gl_data_b=gl_data_b,
            lw_addr_a=lw_voffset_a,
            lw_addr_b=lw_voffset_b,
            lr_addr_a=lr_addr_a,
            lr_addr_b=lr_addr_b,
            valu_a=valu_a,
            valu_b=valu_b,
            valu_c=valu_c,
            valu_d=valu_d,
            valu_acc=valu_acc,
            w_id=w_id,
            w_row=w_row,
            w_col=w_col,
            wt_id=wt_id,
            v_perm_a=v_perm_a,
        )

    def agpr_alloc():
        num_reg_per_thread = config.mfma[0] * config.mfma[1] // config.wavefront_size
        if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
            num_reg_contiguous = 1
        else:
            num_reg_contiguous = min(4, num_reg_per_thread)
        agprs = AgprAlloc(num_reg_per_thread, num_reg_contiguous, [])

        for j in range(config.wave_tiling[1]):
            val = []
            for i in range(config.wave_tiling[0]):
                val.append(agprs.num_reg_per_thread * (i + j * config.wave_tiling[0]))
            agprs.arpgs.append(val)

        return agprs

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
        sgprs = sgpr_alloc()
        context.sgpr_counter = max(context.sgpr_counter, sgprs.end)
        num_sgpr_kernarg = meta.argument_num_sgpr
        kern_arg_sgpr_offset = 0
        context.label(lbl("load_args"))
        context.comment("Load all arguments")
        while num_sgpr_kernarg:
            if num_sgpr_kernarg >= 4:
                context.s_load_dwordx4(
                    SgprRange(sgprs.kern_args + kern_arg_sgpr_offset, 4),
                    SgprRange(sgprs.kern_args_addr, 2),
                    kern_arg_sgpr_offset * 4,
                )
                kern_arg_sgpr_offset += 4
                num_sgpr_kernarg -= 4
            elif num_sgpr_kernarg >= 2:
                context.s_load_dwordx2(
                    SgprRange(sgprs.kern_args + kern_arg_sgpr_offset, 2),
                    SgprRange(sgprs.kern_args_addr, 2),
                    kern_arg_sgpr_offset * 4,
                )
                kern_arg_sgpr_offset += 2
                num_sgpr_kernarg -= 2
            else:
                context.s_load_dword(
                    Sgpr(sgprs.kern_args + kern_arg_sgpr_offset),
                    SgprRange(sgprs.kern_args_addr, 2),
                    kern_arg_sgpr_offset * 4,
                )
                kern_arg_sgpr_offset += 1
                num_sgpr_kernarg -= 1
        context.s_waitcnt(lgkmcnt=0)

        # context.label("test_div")
        # with alloc_tmp_sgpr(4) as stmp:
        #     s0, s1, s2, s3 = stmp.split()
        #     context.s_mov_b32(s0, 5)
        #     context.s_mov_b32(s1, 1)
        #     context.s_div_u32(s2, s3, s0, s1)

        wgm_xcc = getattr(opt, "wgm_xcc", getattr(config, "wgm_xcc", 1))
        target_wgm = opt.wgm if opt.wgm > 1 else (wgm_xcc if wgm_xcc > 1 else 1)
        if target_wgm > 1 or wgm_xcc > 1:
            context.label(lbl("wgm_remap_beg"))
            num_workgroups_x = sgprs.kern_args + 17
            num_workgroups_y = sgprs.kern_args + 18
            if wgm_xcc > 1:
                with alloc_tmp_sgpr(8) as stmps:
                    s_1d, s_total_wg, s_lim, s_q, s_r, s_57, s_stride, stmp = stmps.split()
                    # 1D linear hardware dispatch index: s_1d = wg_id_x + wg_id_y * num_workgroups_x
                    context.s_mul_i32(s_1d, Sgpr(sgprs.wg_id_y), Sgpr(num_workgroups_x))
                    context.s_add_i32(s_1d, s_1d, Sgpr(sgprs.wg_id_x))

                    # Total workgroups: s_total_wg = num_workgroups_x * num_workgroups_y
                    context.s_mul_i32(s_total_wg, Sgpr(num_workgroups_x), Sgpr(num_workgroups_y))

                    # MI300X (gfx942) has 304 CUs total (8 XCCs * 38 CUs)
                    xccg = wgm_xcc * 38 if wgm_xcc <= 8 else wgm_xcc
                    magic_m = get_magic_u32(xccg)
                    effective_wgm = target_wgm if (target_wgm & (target_wgm - 1)) == 0 and target_wgm > 1 else 8
                    log2_wgm = int(math.log2(effective_wgm))

                    # Tail check: if s_1d >= (s_total_wg >> log2_wgm) << log2_wgm: skip WGMXCC permutation
                    context.s_lshr_b32(s_lim, s_total_wg, log2_wgm)
                    context.s_lshl_b32(s_lim, s_lim, log2_wgm)
                    context.s_cmp_ge_u32(s_1d, s_lim)
                    context.s_cbranch_scc1(lbl("wgmxcc_skip"))

                    # q = s_1d // xccg
                    # r = s_1d % xccg
                    context.s_mul_hi_u32(s_q, s_1d, magic_m)
                    context.s_mul_i32(stmp, s_q, xccg)
                    context.s_sub_i32(s_r, s_1d, stmp)

                    # s_57 = (q * xccg) + (r >> log2_wgm)
                    context.s_lshr_b32(s_57, s_r, log2_wgm)
                    context.s_add_i32(s_57, stmp, s_57)

                    # full_chunk = (s_total_wg // xccg) * xccg
                    # tail = s_total_wg - full_chunk
                    # chunk = tail if s_1d >= full_chunk else xccg
                    context.s_mul_hi_u32(s_stride, s_total_wg, magic_m)
                    context.s_mul_i32(s_stride, s_stride, xccg)
                    context.s_sub_i32(stmp, s_total_wg, s_stride)
                    context.s_cmp_ge_u32(s_1d, s_stride)
                    context.s_cselect_b32(s_stride, stmp, xccg)

                    # stride = chunk >> log2_wgm
                    context.s_lshr_b32(s_stride, s_stride, log2_wgm)
                    # local_rem = s_1d & (effective_wgm - 1)
                    context.s_and_b32(stmp, s_1d, effective_wgm - 1)
                    context.s_mul_i32(stmp, s_stride, stmp)
                    # s_1d = s_57 + stride * local_rem
                    context.s_add_i32(s_1d, s_57, stmp)

                    context.label(lbl("wgmxcc_skip"))
                    # Decompose permuted 1D index into (wg_id_x, wg_id_y):
                    # wg_id_m = s_1d % num_workgroups_x  (row index in sgprs.wg_id_x)
                    # wg_id_n = s_1d // num_workgroups_x (col index in sgprs.wg_id_y)
                    context.s_div_u32(Sgpr(sgprs.wg_id_y), Sgpr(sgprs.wg_id_x), s_1d, Sgpr(num_workgroups_x), label_prefix=lbl("wgmxcc_div_"))
            else:
                with alloc_tmp_sgpr(8) as stmps:
                    s_1d, s_w, s_q, s_rem, s_macro_col, s_wgm_eff, s_log_wgm, stmp = stmps.split()
                    # 1D linear hardware dispatch index: s_1d = wg_id_x + wg_id_y * num_workgroups_x
                    context.s_mul_i32(s_1d, Sgpr(sgprs.wg_id_y), Sgpr(num_workgroups_x))
                    context.s_add_i32(s_1d, s_1d, Sgpr(sgprs.wg_id_x))

                    assert (target_wgm & (target_wgm - 1)) == 0, f"WGM must be a power of 2, got {target_wgm}"
                    # Dynamically clamp wgm_eff <= num_workgroups_x to prevent out-of-bounds mapping
                    context.s_mov_b32(s_wgm_eff, target_wgm)
                    context.s_mov_b32(s_log_wgm, int(math.log2(target_wgm)))

                    context.label(lbl("clamp_wgm_loop"))
                    context.s_cmp_le_u32(s_wgm_eff, Sgpr(num_workgroups_x))
                    context.s_cbranch_scc1(lbl("clamp_wgm_done"))
                    context.s_cmp_eq_u32(s_wgm_eff, 1)
                    context.s_cbranch_scc1(lbl("clamp_wgm_done"))
                    context.s_lshr_b32(s_wgm_eff, s_wgm_eff, 1)
                    context.s_sub_i32(s_log_wgm, s_log_wgm, 1)
                    context.s_branch(lbl("clamp_wgm_loop"))
                    context.label(lbl("clamp_wgm_done"))

                    # If clamped wgm_eff == 1, fallback to 2D decomposition
                    context.s_cmp_eq_u32(s_wgm_eff, 1)
                    context.s_cbranch_scc1(lbl("wgm_fallback_2d"))

                    # Standard WGM macro-tile mapping:
                    # x_offset = s_1d & (wgm_eff - 1)
                    context.s_sub_i32(stmp, s_wgm_eff, 1)
                    context.s_and_b32(s_rem, s_1d, stmp)
                    # t = s_1d >> log_wgm
                    context.s_lshr_b32(s_q, s_1d, s_log_wgm)
                    # macro_x = t // num_workgroups_y (in s_macro_col)
                    # y_new = t % num_workgroups_y (in sgprs.wg_id_y)
                    context.s_div_u32(s_macro_col, Sgpr(sgprs.wg_id_y), s_q, Sgpr(num_workgroups_y), label_prefix=lbl("wgm_div_"))
                    # x_new = x_offset + (macro_x << log_wgm)
                    context.s_lshl_b32(stmp, s_macro_col, s_log_wgm)
                    context.s_add_i32(Sgpr(sgprs.wg_id_x), s_rem, stmp)
                    context.s_branch(lbl("wgm_remap_end"))

                    context.label(lbl("wgm_fallback_2d"))
                    context.s_div_u32(Sgpr(sgprs.wg_id_y), Sgpr(sgprs.wg_id_x), s_1d, Sgpr(num_workgroups_x), label_prefix=lbl("wgm_fallback_div_"))
            context.label(lbl("wgm_remap_end"))

        context.comment("Setup Srd{A, B}")
        context.s_mov_b32(Sgpr(sgprs.srd_a + 3), 0x20000)
        context.s_mov_b32(Sgpr(sgprs.srd_b + 3), 0x20000)
        context.s_mov_b64(SgprRange(sgprs.srd_a, 2), SgprRange(sgprs.kern_args, 2))
        context.s_mov_b64(SgprRange(sgprs.srd_b, 2), SgprRange(sgprs.kern_args + 2, 2))
        context.comment("Setup sizes, m, n and k")
        context.s_mov_b32(Sgpr(sgprs.m), Sgpr(sgprs.kern_args + 8))
        context.s_mov_b32(Sgpr(sgprs.n), Sgpr(sgprs.kern_args + 9))
        context.s_mov_b32(Sgpr(sgprs.k), Sgpr(sgprs.kern_args + 10))
        context.s_mov_b32(Sgpr(sgprs.stride_a_0), 1)
        context.s_mov_b32(Sgpr(sgprs.stride_a_1), Sgpr(sgprs.kern_args + 11))
        context.s_mov_b32(Sgpr(sgprs.stride_b_0), 1)
        context.s_mov_b32(Sgpr(sgprs.stride_b_1), Sgpr(sgprs.kern_args + 12))
        context.s_mov_b32(Sgpr(sgprs.stride_c_0), 1)
        context.s_mov_b32(Sgpr(sgprs.stride_c_1), Sgpr(sgprs.kern_args + 13))
        context.s_mov_b32(Sgpr(sgprs.stride_d_0), 1)
        context.s_mov_b32(Sgpr(sgprs.stride_d_1), Sgpr(sgprs.kern_args + 14))

        context.label(lbl("setup_gl_offsets"))
        context.comment("Setup global read offsets")
        if (config.tile_size[0] & (config.tile_size[0] - 1)) == 0:
            context.s_lshl_b32(
                Sgpr(sgprs.row_idx),
                Sgpr(sgprs.wg_id_x),
                int(math.log2(config.tile_size[0])),
            )
        else:
            with alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, config.tile_size[0])
                context.s_mul_i32(
                    Sgpr(sgprs.row_idx),
                    Sgpr(sgprs.wg_id_x),
                    stmp,
                )

        if (config.tile_size[1] & (config.tile_size[1] - 1)) == 0:
            context.s_lshl_b32(
                Sgpr(sgprs.col_idx),
                Sgpr(sgprs.wg_id_y),
                int(math.log2(config.tile_size[1])),
            )
        else:
            with alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, config.tile_size[1])
                context.s_mul_i32(
                    Sgpr(sgprs.col_idx),
                    Sgpr(sgprs.wg_id_y),
                    stmp,
                )

        bpe_log_a = int(math.log2(datatype_size(gemm_config.a_type)))
        bpe_log_b = int(math.log2(datatype_size(gemm_config.b_type)))

        with alloc_tmp_sgpr(1) as tmp:
            if not config.trans_a:
                context.s_mul_i32(tmp, Sgpr(sgprs.stride_a_1), Sgpr(sgprs.k))
            else:
                context.s_mul_i32(tmp, Sgpr(sgprs.stride_a_1), Sgpr(sgprs.m))
            context.s_lshl_b32(Sgpr(sgprs.srd_a + 2), tmp, bpe_log_a)

            if not config.trans_b:
                context.s_mul_i32(tmp, Sgpr(sgprs.n), Sgpr(sgprs.stride_b_1))
            else:
                context.s_mul_i32(tmp, Sgpr(sgprs.k), Sgpr(sgprs.stride_b_1))
            context.s_lshl_b32(Sgpr(sgprs.srd_b + 2), tmp, bpe_log_b)

        if opt.map_k_idx:
            with alloc_tmp_sgpr(1) as tmp:
                context.s_and_b32(tmp, Sgpr(sgprs.wg_id_x), opt.map_k_idx - 1)
                context.s_mul_i32(Sgpr(sgprs.map_k_offset), tmp, config.depth_k)

        if not config.trans_a:
            context.s_lshl_b32(
                Sgpr(sgprs.stride_a_1_bytes),
                Sgpr(sgprs.stride_a_1),
                bpe_log_a,
            )
        else:
            context.s_mov_b32(
                Sgpr(sgprs.stride_a_1_bytes),
                1 << bpe_log_a,
            )

        if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
            context.s_mov_b32(Sgpr(sgprs.s_perm_lo), 0x05040100)
            context.s_mov_b32(Sgpr(sgprs.s_perm_hi), 0x07060302)

        if not config.trans_a:
            context.s_mul_i32(
                Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.row_idx), Sgpr(sgprs.stride_a_0)
            )
        else:
            context.s_mul_i32(
                Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.row_idx), Sgpr(sgprs.stride_a_1)
            )
        context.s_lshl_b32(Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a), bpe_log_a)

        if not config.trans_b:
            context.s_mul_i32(
                Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.col_idx), Sgpr(sgprs.stride_b_1)
            )
        else:
            context.s_mul_i32(
                Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.col_idx), Sgpr(sgprs.stride_b_0)
            )
        context.s_lshl_b32(Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b), bpe_log_b)

        if opt.map_k_idx:
            context.s_mov_b32(Sgpr(sgprs.gl_offset_a_base), Sgpr(sgprs.gl_offset_a))
            context.s_mov_b32(Sgpr(sgprs.gl_offset_b_base), Sgpr(sgprs.gl_offset_b))
        context.s_mov_b32(Sgpr(sgprs.k_idx), 0)
        agprs = agpr_alloc()

        for col in agprs.arpgs:
            for row in col:
                for i in range(row, row + agprs.num_reg_per_thread):
                    context.v_accvgpr_write_b32(AccVgpr(i), 0)

        vgprs = vgpr_alloc(opt)

        def make_lw_a_write(row, vdata):
            return lambda: context.ds_write_inst(config.num_bytes_per_buffer_load[0])(
                Vgpr(row), vdata, config.lds_offset_bytes[0]
            )

        stride_lds_elem_b = (
            config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type)
            if config.trans_b
            else config.depth_k + config.lds_pad_bytes[1] // datatype_size(config.b_type)
        )
        glvw_bytes_b = config.num_bytes_per_buffer_load[1]
        dim0_b = config.depth_k if not config.trans_b else config.tile_size[1]
        num_load_threads0_b = (dim0_b * datatype_size(config.b_type)) // glvw_bytes_b
        num_load_threads1_b = config.num_workitems // num_load_threads0_b
        gl_num_elements_b = glvw_bytes_b // datatype_size(config.b_type)

        def make_lw_b_write(row, vdata, const_offset=0):
            return lambda: context.ds_write_inst(config.num_bytes_per_buffer_load[1])(
                Vgpr(row), vdata, config.lds_offset_bytes[1] + const_offset
            )

        def make_lw_b_write_b32(row, vdata_single, const_offset=0):
            return lambda: context.ds_write_b32(
                Vgpr(row), vdata_single, config.lds_offset_bytes[1] + const_offset
            )

        def make_lw_b_write_b64(row, vdata_pair, const_offset=0):
            return lambda: context.ds_write_b64(
                Vgpr(row), vdata_pair, config.lds_offset_bytes[1] + const_offset
            )

        def lw_a_gen(g_buf_idx: int = 0):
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
                    yield make_lw_a_write(row, vdata)

        def lw_b_gen(g_buf_idx: int = 0, lds_buf_idx: int = 0):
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
                        (j * num_load_threads1_b * stride_lds_elem_b + i * num_load_threads0_b * gl_num_elements_b)
                        * datatype_size(config.b_type)
                        if getattr(config, "direct_to_vgpr_a", False)
                        else 0
                    )
                    if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
                        pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                        const_offset += (const_offset // config.lds_block_size_per_pad_b) * pad_bytes
                    if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds:
                        const_offset += lds_buf_idx * config.lds_swap_offset_bytes
                    yield make_lw_b_write(row, vdata, const_offset)

        def make_lw_b_and_reload_write(row, vdata, j, i, num_dwords_per_load):
            def emit():
                context.ds_write_inst(config.num_bytes_per_buffer_load[1])(
                    Vgpr(row), vdata, config.lds_offset_bytes[1]
                )
                context.buffer_load_inst(num_dwords_per_load)(
                    vdata,
                    Vgpr(vgprs.gl_offset_b[j][i]),
                    SgprRange(sgprs.srd_b, 4),
                    Sgpr(sgprs.gl_offset_b),
                    0,
                )
            return emit

        def lw_b_and_reload_gen(g_buf_idx: int = 0):
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    num_dwords_b = config.num_bytes_per_buffer_load[1] // 4
                    vdata = (
                        VgprRange(
                            vgprs.gl_data_b[g_buf_idx][j][i],
                            num_dwords_b,
                        )
                        if num_dwords_b > 1
                        else Vgpr(vgprs.gl_data_b[g_buf_idx][j][i])
                    )
                    yield make_lw_b_and_reload_write(row, vdata, j, i, num_dwords_b)

        def lw_b_write_nodes_gen(g_buf_idx: int = 0, lds_buf_idx: int = 0):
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
                        (j * num_load_threads1_b * stride_lds_elem_b + i * num_load_threads0_b * gl_num_elements_b)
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
                            yield make_lw_b_write_b64(row, v_pair, const_offset + d * 8), row, v_pair, group_idx, d
                    elif getattr(config, "split_lds_write_b32", False) and config.num_bytes_per_buffer_load[1] == 16:
                        base_v = vgprs.gl_data_b[g_buf_idx][j][i]
                        for d in range(4):
                            v_single = Vgpr(base_v + d)
                            yield make_lw_b_write_b32(row, v_single, const_offset + d * 4), row, v_single, group_idx, d
                    else:
                        yield make_lw_b_write(row, vdata, const_offset), row, vdata, group_idx, 0
                    group_idx += 1

        def reload_b_nodes_gen(g_buf_idx: int = 0):
            group_idx = 0
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    num_dwords_b = config.num_bytes_per_buffer_load[1] // 4
                    vdata = (
                        VgprRange(
                            vgprs.gl_data_b[g_buf_idx][j][i],
                            num_dwords_b,
                        )
                        if num_dwords_b > 1
                        else Vgpr(vgprs.gl_data_b[g_buf_idx][j][i])
                    )
                    yield make_gl_b_load(vdata, j, i, num_dwords_b), vdata, group_idx
                    group_idx += 1

        def lw_a(g_buf_idx: int = 0):
            for inst in lw_a_gen(g_buf_idx):
                inst()

        def lw_b(g_buf_idx: int = 0, lds_buf_idx: int = 0):
            for inst in lw_b_gen(g_buf_idx, lds_buf_idx):
                inst()
        context.label(lbl("addr_calculations"))
        if getattr(config, "direct_to_vgpr_a", False):
            if not config.trans_a:
                context.comment("DTVA NN: 100% coalesced gl_addr_a calculation")
                context.v_lshrrev_b32(Vgpr(vgprs.t_row), 6, Vgpr(vgprs.t_id))       # w_id
                context.v_and_b32(Vgpr(vgprs.t_col), 63, Vgpr(vgprs.t_id))          # wt_id

                with alloc_tmp_vgpr(1) as v_k_base:
                    # t_grp = wt_id >> 4 (0..3)
                    context.v_lshrrev_b32(v_k_base, 4, Vgpr(vgprs.t_col))
                    # k_base = t_grp * 8 if config.vector_ds_read else t_grp * 4
                    k_grp_shift = 3 if config.vector_ds_read else 2
                    context.v_lshlrev_b32(v_k_base, k_grp_shift, v_k_base)

                    # t_row = wt_id & 15 (0..15)
                    context.v_and_b32(Vgpr(vgprs.t_col), 15, Vgpr(vgprs.t_col))

                    # m_wave_stride = wave_tiling[0] * mfma[0] (e.g. 8 * 16 = 128)
                    m_wave_stride = config.wave_tiling[0] * config.mfma[0]
                    if (m_wave_stride & (m_wave_stride - 1)) == 0:
                        context.v_lshlrev_b32(Vgpr(vgprs.t_row), int(math.log2(m_wave_stride)), Vgpr(vgprs.t_row))
                    else:
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, m_wave_stride)
                            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)

                    # row_base = w_id * m_wave_stride + t_row * wave_tiling[0]
                    if (config.wave_tiling[0] & (config.wave_tiling[0] - 1)) == 0:
                        context.v_lshlrev_b32(Vgpr(vgprs.t_col), int(math.log2(config.wave_tiling[0])), Vgpr(vgprs.t_col))
                    else:
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, config.wave_tiling[0])
                            context.v_mul_lo_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), stmp)

                    context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.t_col)) # v_row_base

                    # v_base = (v_row_base + v_k_base * stride_a_1) * 2 bytes
                    context.v_mul_lo_u32(v_k_base, v_k_base, Sgpr(sgprs.stride_a_1))
                    context.v_add_u32(v_k_base, v_k_base, Vgpr(vgprs.t_row))
                    context.v_lshlrev_b32(v_k_base, 1, v_k_base) # v_base in bytes

                    # 16 column offsets:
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
                            with alloc_tmp_sgpr(1) as stmp:
                                context.s_mov_b32(stmp, k_const)
                                context.s_mul_i32(stmp, stmp, Sgpr(sgprs.stride_a_1_bytes))
                                context.v_add_u32(dst_reg, v_k_base, stmp)
            else:
                context.comment("DTVA TN: gl_addr_a calculation")
                context.v_lshrrev_b32(Vgpr(vgprs.t_row), 6, Vgpr(vgprs.t_id))       # w_id
                context.v_and_b32(Vgpr(vgprs.t_col), 63, Vgpr(vgprs.t_id))          # wt_id

                with alloc_tmp_vgpr(1) as v_k_base:
                    bpe_log_a = int(math.log2(datatype_size(config.a_type)))
                    context.v_and_b32(v_k_base, 48, Vgpr(vgprs.t_col))              # wt_id & 48
                    if bpe_log_a > 0:
                        context.v_lshrrev_b32(v_k_base, bpe_log_a, v_k_base)        # k_base = (wt_id // 16) * (16 // bpe)

                    context.v_and_b32(Vgpr(vgprs.t_col), 15, Vgpr(vgprs.t_col))      # wt_id & 15
                    m_per_wave = config.wave_tiling[0] * config.mfma[0]
                    if (m_per_wave & (m_per_wave - 1)) == 0:
                        context.v_lshlrev_b32(Vgpr(vgprs.t_row), int(math.log2(m_per_wave)), Vgpr(vgprs.t_row))
                    else:
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, m_per_wave)
                            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                    context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.t_col)) # base m0

                    for i in range(config.wave_tiling[0]):
                        dst_reg = Vgpr(vgprs.gl_offset_a[0][i])
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, 16 * i)
                            context.v_add_u32(dst_reg, Vgpr(vgprs.t_row), stmp)
                            context.v_mul_lo_u32(dst_reg, dst_reg, Sgpr(sgprs.stride_a_1))
                            context.v_add_u32(dst_reg, dst_reg, v_k_base)
                            if bpe_log_a > 0:
                                context.v_lshlrev_b32(dst_reg, bpe_log_a, dst_reg)
        else:
            gl_num_elements_a = config.num_bytes_per_buffer_load[0] // datatype_size(
                config.a_type
            )
            dim0_a = config.depth_k if config.trans_a else config.tile_size[0]
            dim1_a = config.tile_size[0] if config.trans_a else config.depth_k
            num_load_threads0_a = dim0_a // gl_num_elements_a
            num_load_threads1_a = config.num_workitems // num_load_threads0_a
            context.v_and_b32(
                Vgpr(vgprs.t_row),
                Vgpr(vgprs.t_id),
                dim0_a // gl_num_elements_a - 1,
            )
            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), gl_num_elements_a)
            context.v_lshrrev_b32(
                Vgpr(vgprs.t_col), int(math.log2(num_load_threads0_a)), Vgpr(vgprs.t_id)
            )

            for j, col in enumerate(vgprs.gl_offset_a):
                for i, row in enumerate(col):
                    with alloc_tmp_sgpr(1) as stmp:
                        context.comment(f"gl_addr_a_{i}_{j}")
                        context.s_mov_b32(stmp, j * num_load_threads1_a)
                        context.v_add_u32(
                            Vgpr(vgprs.gl_offset_a[j][i]), Vgpr(vgprs.t_col), stmp
                        )
                        context.v_mul_lo_u32(
                            Vgpr(vgprs.gl_offset_a[j][i]),
                            Vgpr(vgprs.gl_offset_a[j][i]),
                            Sgpr(sgprs.stride_a_1),
                        )
                        context.v_add_u32(
                            Vgpr(vgprs.gl_offset_a[j][i]),
                            Vgpr(vgprs.gl_offset_a[j][i]),
                            Vgpr(vgprs.t_row),
                        )
                        context.s_mov_b32(stmp, i * num_load_threads0_a * gl_num_elements_a)
                        context.v_add_u32(
                            Vgpr(vgprs.gl_offset_a[j][i]),
                            Vgpr(vgprs.gl_offset_a[j][i]),
                            stmp,
                        )
                        context.v_mul_lo_u32(
                            Vgpr(vgprs.gl_offset_a[j][i]),
                            datatype_size(config.a_type),
                            Vgpr(vgprs.gl_offset_a[j][i]),
                        )

        gl_num_elements_b = config.num_bytes_per_buffer_load[1] // datatype_size(
            config.b_type
        )
        dim0_b = config.tile_size[1] if config.trans_b else config.depth_k
        dim1_b = config.depth_k if config.trans_b else config.tile_size[1]
        num_load_threads0_b = dim0_b // gl_num_elements_b
        num_load_threads1_b = config.num_workitems // num_load_threads0_b
        context.v_and_b32(
            Vgpr(vgprs.t_row), Vgpr(vgprs.t_id), dim0_b // gl_num_elements_b - 1
        )
        context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), gl_num_elements_b)
        context.v_lshrrev_b32(
            Vgpr(vgprs.t_col), int(math.log2(num_load_threads0_b)), Vgpr(vgprs.t_id)
        )

        for j, col in enumerate(vgprs.gl_offset_b):
            for i, row in enumerate(col):
                with alloc_tmp_sgpr(1) as stmp:
                    context.comment(f"gl_addr_b_{i}_{j}")
                    context.s_mov_b32(stmp, j * num_load_threads1_b)
                    context.v_add_u32(
                        Vgpr(vgprs.gl_offset_b[j][i]), Vgpr(vgprs.t_col), stmp
                    )
                    context.v_mul_lo_u32(
                        Vgpr(vgprs.gl_offset_b[j][i]),
                        Vgpr(vgprs.gl_offset_b[j][i]),
                        Sgpr(sgprs.stride_b_1),
                    )
                    context.v_add_u32(
                        Vgpr(vgprs.gl_offset_b[j][i]),
                        Vgpr(vgprs.gl_offset_b[j][i]),
                        Vgpr(vgprs.t_row),
                    )
                    context.s_mov_b32(stmp, i * num_load_threads0_b * gl_num_elements_b)
                    context.v_add_u32(
                        Vgpr(vgprs.gl_offset_b[j][i]),
                        Vgpr(vgprs.gl_offset_b[j][i]),
                        stmp,
                    )
                    context.v_mul_lo_u32(
                        Vgpr(vgprs.gl_offset_b[j][i]),
                        datatype_size(config.b_type),
                        Vgpr(vgprs.gl_offset_b[j][i]),
                    )

        valu_num_vgpr_a = max(1, config.wave_tiling[0] // 2)

        def make_dtva_nn_load(dst, offset_idx):
            fn = lambda: context.buffer_load_inst(valu_num_vgpr_a)(
                dst,
                Vgpr(vgprs.gl_offset_a[0][offset_idx]),
                SgprRange(sgprs.srd_a, 4),
                Sgpr(sgprs.gl_offset_a),
                0,
            )
            return fn

        def gl_a_nn_step_gen(target_buf: int, u: int):
            for c in range(4):
                offset_idx = 4 * u + c
                dst = (
                    VgprRange(vgprs.valu_a[target_buf][0][c], valu_num_vgpr_a)
                    if valu_num_vgpr_a > 1
                    else Vgpr(vgprs.valu_a[target_buf][0][c])
                )
                yield make_dtva_nn_load(dst, offset_idx)

        def emit_permute_a(comp_buf: int):
            for node in make_perm_nodes_a(comp_buf):
                node.emit(context)

        def make_perm_nodes_a(comp_buf: int):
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

        def make_dtva_load(dst, row_idx, const_offset):
            fn = lambda: context.buffer_load_dwordx4(
                dst,
                Vgpr(vgprs.gl_offset_a[0][row_idx]),
                SgprRange(sgprs.srd_a, 4),
                Sgpr(sgprs.gl_offset_a),
                const_offset,
            )
            return fn

        def gl_a_chunk_gen(target_buf_idx: int, pair_idx: int, start_row: int, count: int, const_base: int = 0):
            pair_k_bytes = pair_idx * (config.depth_k // 2) * datatype_size(config.a_type)
            for r in range(start_row, start_row + count):
                dst = VgprRange(vgprs.valu_a[target_buf_idx][0][r], 4)
                yield make_dtva_load(dst, r, const_base + pair_k_bytes)

        def gl_a_pair_gen(pair_idx: int, const_base: int = 0, target_buf_idx: int = None):
            t_buf = pair_idx if target_buf_idx is None else target_buf_idx
            yield from gl_a_chunk_gen(t_buf, pair_idx, 0, config.wave_tiling[0], const_base)

        def make_gl_a_load(dst, j, i, num_dwords_per_load):
            return lambda: context.buffer_load_inst(num_dwords_per_load)(
                dst,
                Vgpr(vgprs.gl_offset_a[j][i]),
                SgprRange(sgprs.srd_a, 4),
                Sgpr(sgprs.gl_offset_a),
                0,
            )

        def make_gl_b_load(dst, j, i, num_dwords_per_load):
            return lambda: context.buffer_load_inst(num_dwords_per_load)(
                dst,
                Vgpr(vgprs.gl_offset_b[j][i]),
                SgprRange(sgprs.srd_b, 4),
                Sgpr(sgprs.gl_offset_b),
                0,
            )

        def gl_a_gen(g_buf_idx: int = 0):
            if getattr(config, "direct_to_vgpr_a", False):
                if not config.trans_a:
                    for u in range(config.num_unrolled_iters):
                        yield from gl_a_nn_step_gen(u, u)
                else:
                    yield from gl_a_pair_gen(0)
                    yield from gl_a_pair_gen(1)
                return
            for j, col in enumerate(vgprs.gl_data_a[g_buf_idx]):
                for i, row in enumerate(col):
                    num_dwords_per_load = (
                        gl_num_elements_a * datatype_size(config.a_type) // 4
                    )
                    dst = (
                        VgprRange(row, num_dwords_per_load)
                        if num_dwords_per_load > 1
                        else Vgpr(row)
                    )
                    yield make_gl_a_load(dst, j, i, num_dwords_per_load)

        def gl_b_gen(g_buf_idx: int = 0):
            for j, col in enumerate(vgprs.gl_data_b[g_buf_idx]):
                for i, row in enumerate(col):
                    num_dwords_per_load = (
                        gl_num_elements_b * datatype_size(config.b_type) // 4
                    )
                    dst = (
                        VgprRange(row, num_dwords_per_load)
                        if num_dwords_per_load > 1
                        else Vgpr(row)
                    )
                    yield make_gl_b_load(dst, j, i, num_dwords_per_load)

        def gl_a(g_buf_idx: int = 0):
            context.comment(f"gl_a {g_buf_idx}")
            for inst in gl_a_gen(g_buf_idx):
                inst()

        def gl_b(g_buf_idx: int = 0):
            context.comment(f"gl_b {g_buf_idx}")
            for inst in gl_b_gen(g_buf_idx):
                inst()

        num_gl_insts = len(list(gl_a_gen(0))) + len(list(gl_b_gen(0)))

        def set_next_gl_soffset_a_from_k_idx(offset_idx=0):
            context.comment(f"map k index A, offset_idx: {offset_idx}")
            with alloc_tmp_sgpr(1) as stmp:
                context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k_idx), Sgpr(sgprs.map_k_offset))
                if offset_idx != 0:
                    context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), offset_idx)

                # wrap around if mapped_k_idx >= k
                context.s_sub_i32(stmp, Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
                context.s_cmp_lt_u32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
                context.s_cselect_b32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), stmp)

                if not config.trans_a:
                    context.s_mul_i32(stmp, Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.stride_a_1_bytes))
                else:
                    context.s_lshl_b32(stmp, Sgpr(sgprs.mapped_k_idx), bpe_log_a)
                context.s_add_i32(Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a_base), stmp)

        def set_next_gl_soffset_b_from_k_idx(offset_idx=0):
            context.comment(f"map k index B, offset_idx: {offset_idx}")
            with alloc_tmp_sgpr(1) as stmp:
                context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k_idx), Sgpr(sgprs.map_k_offset))
                if offset_idx != 0:
                    context.s_add_i32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), offset_idx)

                # wrap around if mapped_k_idx >= k
                context.s_sub_i32(stmp, Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
                context.s_cmp_lt_u32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.k))
                context.s_cselect_b32(Sgpr(sgprs.mapped_k_idx), Sgpr(sgprs.mapped_k_idx), stmp)

                if not config.trans_b:
                    context.s_lshl_b32(stmp, Sgpr(sgprs.mapped_k_idx), bpe_log_b)
                else:
                    context.s_lshl_b32(stmp, Sgpr(sgprs.stride_b_1), bpe_log_b)
                    context.s_mul_i32(stmp, Sgpr(sgprs.mapped_k_idx), stmp)
                context.s_add_i32(Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b_base), stmp)

        def set_next_gl_soffsets_from_k_idx(offset_idx=0):
            set_next_gl_soffset_a_from_k_idx(offset_idx)
            set_next_gl_soffset_b_from_k_idx(offset_idx)

        def gl_increments():
            with alloc_tmp_sgpr(1) as stmp:
                context.comment("gl_offset increments for unrolled loop")
                if not config.trans_a:
                    context.s_mul_i32(
                        stmp,
                        Sgpr(sgprs.stride_a_1),
                        config.depth_k * datatype_size(config.a_type),
                    )
                    context.s_add_i32(
                        Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a), stmp
                    )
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
                    context.s_add_i32(
                        Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b), stmp
                    )

        def gl_increments_a():
            with alloc_tmp_sgpr(1) as stmp:
                context.comment("gl_offset_a increment for unrolled loop")
                if not config.trans_a:
                    context.s_mul_i32(
                        stmp,
                        Sgpr(sgprs.stride_a_1),
                        config.depth_k * datatype_size(config.a_type),
                    )
                    context.s_add_i32(
                        Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a), stmp
                    )
                else:
                    context.s_add_i32(
                        Sgpr(sgprs.gl_offset_a),
                        Sgpr(sgprs.gl_offset_a),
                        config.depth_k * datatype_size(config.a_type),
                    )

        def gl_increments_b():
            with alloc_tmp_sgpr(1) as stmp:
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
                    context.s_add_i32(
                        Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b), stmp
                    )

        def swap_lds_write_addr():
            if config.single_buffer_lds:
                return
            context.comment("swap ds write address")
            context.s_mov_b32(Sgpr(sgprs.lds_start_addr), config.lds_swap_offset_bytes)
            for j, col in enumerate(vgprs.lw_addr_a):
                for i, row in enumerate(col):
                    context.v_add_u32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_start_addr))

            if getattr(config, "direct_to_vgpr_a", False):
                context.v_add_u32(Vgpr(vgprs.lw_addr_b[0][0]), Vgpr(vgprs.lw_addr_b[0][0]), Sgpr(sgprs.lds_start_addr))
            else:
                for j, col in enumerate(vgprs.lw_addr_b):
                    for i, row in enumerate(col):
                        context.v_add_u32(Vgpr(row), Vgpr(row), Sgpr(sgprs.lds_start_addr))

        if not getattr(config, "direct_to_vgpr_a", False):
            # First calculate the write offsets base (which starts at buffer index 0)
            context.comment("lw_a")
            context.v_and_b32(
                Vgpr(vgprs.t_row),
                Vgpr(vgprs.t_id),
                dim0_a // gl_num_elements_a - 1,
            )

            context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), gl_num_elements_a)
            context.v_lshrrev_b32(
                Vgpr(vgprs.t_col), int(math.log2(num_load_threads0_a)), Vgpr(vgprs.t_id)
            )

            stride_lds_elem_a = (
                config.depth_k + config.lds_pad_bytes[0] // datatype_size(config.a_type)
                if config.trans_a
                else config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type)
            )
            for j, col in enumerate(vgprs.lw_addr_a):
                for i, row in enumerate(col):
                    with alloc_tmp_sgpr(1) as stmp:
                        context.comment(f"lw_addr_a_{i}_{j}")
                        context.s_mov_b32(stmp, j * num_load_threads1_a)
                        context.v_add_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                        context.s_mov_b32(stmp, stride_lds_elem_a)
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(row), stmp)
                        context.s_mov_b32(stmp, i * num_load_threads0_a * gl_num_elements_a)
                        context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.a_type))

        context.comment("lw_b")
        context.v_and_b32(
            Vgpr(vgprs.t_row), Vgpr(vgprs.t_id), dim0_b // gl_num_elements_b - 1
        )
        context.v_mul_lo_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), gl_num_elements_b)
        context.v_lshrrev_b32(
            Vgpr(vgprs.t_col), int(math.log2(num_load_threads0_b)), Vgpr(vgprs.t_id)
        )

        stride_lds_elem_b = (
            config.tile_size[1]
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0
            else (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        ) if config.trans_b else (
            config.depth_k
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0
            else (config.depth_k + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        )
        if getattr(config, "direct_to_vgpr_a", False):
            row = vgprs.lw_addr_b[0][0]
            with alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, stride_lds_elem_b)
                context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
            context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
            context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
                shift_div = int(math.log2(config.lds_block_size_per_pad_b))
                pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                shift_mul = int(math.log2(pad_bytes))
                with alloc_tmp_vgpr(1) as vtmp:
                    context.v_lshrrev_b32(vtmp, shift_div, Vgpr(row))
                    context.v_lshlrev_b32(vtmp, shift_mul, vtmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), vtmp)
        else:
            for j, col in enumerate(vgprs.lw_addr_b):
                for i, row in enumerate(col):
                    with alloc_tmp_sgpr(1) as stmp:
                        context.comment(f"lw_addr_b_{i}_{j}")
                        context.s_mov_b32(stmp, j * num_load_threads1_b)
                        context.v_add_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                        context.s_mov_b32(stmp, stride_lds_elem_b)
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(row), stmp)
                        context.s_mov_b32(stmp, i * num_load_threads0_b * gl_num_elements_b)
                        context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(row), datatype_size(config.b_type))

        # Perform prefetch loop config.vmem_stage times
        if opt.map_k_idx:
            set_next_gl_soffsets_from_k_idx(0)

        if getattr(config, "direct_to_vgpr_a", False):
            if config.single_buffer_lds:
                if not config.trans_a:
                    context.comment("DTVA NN prefetch: issue Tile 0 A (all 4 steps) and B")
                    for u in range(config.num_unrolled_iters):
                        for inst in gl_a_nn_step_gen(target_buf=u, u=u):
                            inst()
                else:
                    context.comment("DTVA prefetch: issue Tile 0 A pair 0, pair 1 and B")
                    for inst in gl_a_pair_gen(0, const_base=0):
                        inst()
                    for inst in gl_a_pair_gen(1, const_base=0):
                        inst()
                gl_b(0)

                context.comment("DTVA prefetch: wait for Tile 0 loads")
                context.s_waitcnt(vmcnt=0)

                context.comment("DTVA prefetch: write Tile 0 B to LDS")
                lw_b(0)
                swap_lds_write_addr()

                if opt.map_k_idx:
                    set_next_gl_soffset_a_from_k_idx(1 * config.depth_k)
                    set_next_gl_soffset_b_from_k_idx(1 * config.depth_k)
                else:
                    gl_increments_a()
                    gl_increments_b()

                context.comment("DTVA prefetch: issue Tile 1 B")
                gl_b(0)

                if opt.map_k_idx:
                    set_next_gl_soffset_b_from_k_idx(2 * config.depth_k)
                else:
                    gl_increments_b()

                if getattr(config, "dtva_pgr2", False) and not (not config.single_buffer_lds and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False)):
                    context.comment("DTVA PGR2 prefetch: issue Tile 1 A pair 0 -> valu_a[2]")
                    for inst in gl_a_pair_gen(0, const_base=0, target_buf_idx=2):
                        inst()

                context.comment("DTVA prefetch: sync LDS for B")
                context.s_waitcnt(lgkmcnt=0)
                context.s_barrier()
            else:
                # PGR2 Double-Buffered LDS + 2-Stage VGPR Staging Prologue
                context.comment("PGR2 DTVA prefetch: issue Tile 0 A and Tile 0 B")
                if not config.trans_a:
                    for u in range(config.num_unrolled_iters):
                        for inst in gl_a_nn_step_gen(target_buf=u, u=u):
                            inst()
                else:
                    for inst in gl_a_pair_gen(0, const_base=0):
                        inst()
                    for inst in gl_a_pair_gen(1, const_base=0):
                        inst()
                gl_b(0)

                context.comment("PGR2 DTVA prefetch: wait for Tile 0 loads")
                context.s_waitcnt(vmcnt=0)

                context.comment("PGR2 DTVA prefetch: write Tile 0 B to LDS Buffer 0")
                if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds:
                    lw_b(0, lds_buf_idx=0)
                else:
                    lw_b(0)

                # Wait for LDS write to complete and sync workgroup
                context.comment("PGR2 DTVA prefetch: sync LDS for Buffer 0")
                context.s_waitcnt(lgkmcnt=0)
                context.s_barrier()

                if opt.map_k_idx:
                    set_next_gl_soffset_a_from_k_idx(1 * config.depth_k)
                    set_next_gl_soffset_b_from_k_idx(1 * config.depth_k)
                else:
                    gl_increments_a()
                    gl_increments_b()

                # Issue Tile 1 B into gl_data_b[0] BEFORE Tile 1 A pair 0 so FIFO order is [T1_B, T1_A0, T2_B]
                context.comment("PGR2 DTVA prefetch: issue Tile 1 B -> gl_data_b[0] (VGPR staged)")
                gl_b(0)

                if getattr(config, "dtva_pgr2", False) and not (not config.single_buffer_lds and getattr(config, "ds_read_b128", False) and not getattr(config, "split_lds_read_b64", False)):
                    context.comment("DTVA PGR2 prefetch: issue Tile 1 A pair 0 -> valu_a[2]")
                    for inst in gl_a_pair_gen(0, const_base=0, target_buf_idx=2):
                        inst()

                if opt.map_k_idx:
                    set_next_gl_soffset_b_from_k_idx(2 * config.depth_k)
                else:
                    gl_increments_b()

                context.comment("PGR2 DTVA prefetch: issue Tile 2 B -> gl_data_b[1] (VGPR staged)")
                gl_b(1)

                # Set next reload offset ready for Tile 3 in Iteration 0 Step 2
                if opt.map_k_idx:
                    set_next_gl_soffset_b_from_k_idx(3 * config.depth_k)
                else:
                    gl_increments_b()
        elif config.single_buffer_lds and config.vmem_stage >= 2:
            # Triple-buffered VMEM prefetch for single-buffered LDS:
            # Issue Tile 0 -> buf 0
            context.comment("triple-buffer prefetch: issue Tile 0 -> buf 0")
            gl_a(0)
            gl_b(0)
            if opt.map_k_idx:
                set_next_gl_soffsets_from_k_idx(1 * config.depth_k)
            else:
                gl_increments()

            # Issue Tile 1 -> buf 1
            context.comment("triple-buffer prefetch: issue Tile 1 -> buf 1")
            gl_a(1)
            gl_b(1)
            if opt.map_k_idx:
                set_next_gl_soffsets_from_k_idx(2 * config.depth_k)
            else:
                gl_increments()

            # Wait for Tile 0 (leaving Tile 1 in flight)
            context.comment("triple-buffer prefetch: wait for Tile 0")
            context.s_waitcnt(vmcnt=num_gl_insts)

            # Write Tile 0 to LDS
            context.comment("triple-buffer prefetch: write Tile 0 to LDS")
            lw_a(0)
            lw_b(0)

            # Issue Tile 2 -> buf 2 (now Tiles 1 and 2 are in flight)
            context.comment("triple-buffer prefetch: issue Tile 2 -> buf 2")
            gl_a(2)
            gl_b(2)
            if opt.map_k_idx:
                set_next_gl_soffsets_from_k_idx(3 * config.depth_k)
            else:
                gl_increments()

            # Synchronize Tile 0 in LDS
            context.comment("triple-buffer prefetch: sync LDS")
            context.s_waitcnt(lgkmcnt=0)
            context.s_barrier()
        else:
            for stage in range(config.vmem_stage):
                context.comment(f"prefetch stage {stage}")
                reg_buf_idx = stage % 2
                gl_a(reg_buf_idx)
                gl_b(reg_buf_idx)

                context.s_waitcnt(vmcnt=0)
                lw_a(reg_buf_idx)
                lw_b(reg_buf_idx)

                # Increment global offsets for the next stage tile
                if opt.map_k_idx:
                    set_next_gl_soffsets_from_k_idx((stage + 1) * config.depth_k)
                else:
                    gl_increments()

                # Swap write addresses to the next stage buffer
                swap_lds_write_addr()

            # Issue the final outstanding prefetch (stage = config.vmem_stage)
            # which will be in flight during the first outer loop iteration
            context.comment(f"outstanding prefetch stage {config.vmem_stage}")
            reg_buf_idx = config.vmem_stage % 2
            gl_a(reg_buf_idx)
            gl_b(reg_buf_idx)

            if opt.map_k_idx:
                set_next_gl_soffsets_from_k_idx((config.vmem_stage + 1) * config.depth_k)
            else:
                gl_increments()
        context.label(lbl("lds_wave_offsets"))
        context.comment("lds read addresses: wave offsets")
        context.v_lshrrev_b32(Vgpr(vgprs.w_id), 6, Vgpr(vgprs.t_id))
        context.v_and_b32(
            Vgpr(vgprs.wt_id), config.wavefront_size - 1, Vgpr(vgprs.t_id)
        )
        context.v_lshrrev_b32(
            Vgpr(vgprs.w_col), int(math.log2(config.wave_group[0])), Vgpr(vgprs.w_id)
        )
        context.v_mul_lo_u32(Vgpr(vgprs.w_col), Vgpr(vgprs.w_col), config.mfma[1])
        context.v_and_b32(Vgpr(vgprs.w_row), config.wave_group[0] - 1, Vgpr(vgprs.w_id))
        context.v_mul_lo_u32(Vgpr(vgprs.w_row), Vgpr(vgprs.w_row), config.mfma[0])

        if not getattr(config, "direct_to_vgpr_a", False):
            context.comment("lds read addresses: thread offsets a")
            context.v_and_b32(Vgpr(vgprs.t_row), config.mfma[0] - 1, Vgpr(vgprs.wt_id))
            context.v_lshrrev_b32(
                Vgpr(vgprs.t_col), int(math.log2(config.mfma[0])), Vgpr(vgprs.wt_id)
            )
            elements_per_lr_a = (
                16 // datatype_size(config.a_type)
                if getattr(config, "ds_read_b128", False)
                else config.num_elements_per_ds_read[0]
            )
            if elements_per_lr_a > 1:
                context.v_lshlrev_b32(
                    Vgpr(vgprs.t_col), int(math.log2(elements_per_lr_a)), Vgpr(vgprs.t_col)
                )
            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.w_row))

            stride_lds_elem_a = (
                config.depth_k + config.lds_pad_bytes[0] // datatype_size(config.a_type)
                if config.trans_a
                else config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type)
            )
            if getattr(config, "single_lds_base", False):
                row = vgprs.lr_addr_a[0][0]
                with alloc_tmp_sgpr(1) as stmp:
                    context.s_mov_b32(stmp, stride_lds_elem_a)
                    if not config.trans_a:
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                        context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                    else:
                        context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                        context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                    context.v_mul_lo_u32(
                        Vgpr(row), Vgpr(row), datatype_size(config.a_type)
                    )
            else:
                for j, col in enumerate(vgprs.lr_addr_a):
                    for i, row in enumerate(col):
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_mov_b32(stmp, stride_lds_elem_a)
                            if not config.trans_a:
                                context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                                context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                            else:
                                context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                                context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                            context.v_mul_lo_u32(
                                Vgpr(row), Vgpr(row), datatype_size(config.a_type)
                            )
                            context.s_mov_b32(stmp, config.wave_group[0] * config.mfma[0])
                            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)

        context.comment("lds read addresses: thread offsets b")
        context.v_and_b32(Vgpr(vgprs.t_col), config.mfma[1] - 1, Vgpr(vgprs.wt_id))
        vwb = getattr(config, "vwb", 1)
        if vwb > 1 and not config.trans_b:
            context.v_lshlrev_b32(
                Vgpr(vgprs.t_col), int(math.log2(vwb)), Vgpr(vgprs.t_col)
            )
        context.v_lshrrev_b32(
            Vgpr(vgprs.t_row), int(math.log2(config.mfma[1])), Vgpr(vgprs.wt_id)
        )
        elements_per_lr_b = (
            16 // datatype_size(config.b_type)
            if (getattr(config, "ds_read_b128", False) or getattr(config, "direct_to_vgpr_a", False))
            else config.num_elements_per_ds_read[1]
        )
        if elements_per_lr_b > 1:
            context.v_lshlrev_b32(
                Vgpr(vgprs.t_row), int(math.log2(elements_per_lr_b)), Vgpr(vgprs.t_row)
            )
        context.v_add_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), Vgpr(vgprs.w_col))

        stride_lds_elem_b = (
            config.tile_size[1]
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0
            else (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        ) if config.trans_b else (
            config.depth_k
            if getattr(config, "lds_block_size_per_pad_b", 0) > 0
            else (config.depth_k + config.lds_pad_bytes[1] // datatype_size(config.b_type))
        )
        if getattr(config, "single_lds_base", False):
            row = vgprs.lr_addr_b[0][0]
            with alloc_tmp_sgpr(1) as stmp:
                context.s_mov_b32(stmp, stride_lds_elem_b)
                if not config.trans_b:
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                else:
                    context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                    context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                context.v_mul_lo_u32(
                    Vgpr(row), Vgpr(row), datatype_size(config.b_type)
                )
                if getattr(config, "lds_block_size_per_pad_b", 0) > 0 and getattr(config, "lds_pad_b", 0) > 0:
                    shift_div = int(math.log2(config.lds_block_size_per_pad_b))
                    pad_bytes = config.lds_pad_b * datatype_size(config.b_type)
                    shift_mul = int(math.log2(pad_bytes))
                    with alloc_tmp_vgpr(1) as vtmp:
                        context.v_lshrrev_b32(vtmp, shift_div, Vgpr(row))
                        context.v_lshlrev_b32(vtmp, shift_mul, vtmp)
                        context.v_add_u32(Vgpr(row), Vgpr(row), vtmp)
                if config.vector_ds_read:
                    context.s_mov_b32(stmp, config.lds_offset_bytes[1])
                    context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
        else:
            for j, col in enumerate(vgprs.lr_addr_b):
                for i, row in enumerate(col):
                    with alloc_tmp_sgpr(1) as stmp:
                        context.s_mov_b32(stmp, stride_lds_elem_b)
                        if not config.trans_b:
                            context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_col), stmp)
                            context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_row))
                        else:
                            context.v_mul_lo_u32(Vgpr(row), Vgpr(vgprs.t_row), stmp)
                            context.v_add_u32(Vgpr(row), Vgpr(row), Vgpr(vgprs.t_col))
                        context.v_mul_lo_u32(
                            Vgpr(row), Vgpr(row), datatype_size(config.b_type)
                        )
                        if config.vector_ds_read:
                            context.s_mov_b32(stmp, config.lds_offset_bytes[1])
                            context.v_add_u32(Vgpr(row), Vgpr(row), stmp)
                        context.s_mov_b32(stmp, config.wave_group[1] * config.mfma[1])
                        context.v_add_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), stmp)

        context.comment("sync prefetch")
        context.s_waitcnt(lgkmcnt=0)
        context.s_barrier()

        unrolled_lr_offset_a, unrolled_lr_offset_b = (
            (0, 0) if config.vector_ds_read else config.lds_offset_bytes
        )

        step_k_bytes_a = (
            config.mfma[3]
            * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
            * datatype_size(config.a_type)
            if not config.trans_a
            else config.mfma[3] * datatype_size(config.a_type)
        )
        step_k_bytes_b = (
            config.mfma[3] * datatype_size(config.b_type)
            if not config.trans_b
            else (
                config.mfma[3]
                * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                * datatype_size(config.b_type)
            )
        )

        def make_lr_a_read(row, j, i, offset):
            if getattr(config, "single_lds_base", False):
                static_offset = (
                    i * config.wave_group[0] * config.mfma[0] * stride_lds_elem_a * datatype_size(config.a_type)
                    if config.trans_a
                    else i * config.wave_group[0] * config.mfma[0] * datatype_size(config.a_type)
                )
                total_offset = offset + static_offset
                if getattr(config, "ds_read_b128", False):
                    dst = VgprRange(row, 4)
                    return lambda: context.ds_read_b128(
                        dst, Vgpr(vgprs.lr_addr_a[0][0]), total_offset
                    )
                elif config.vector_ds_read:
                    dst = VgprRange(row, 4)
                    offset0 = total_offset // 8
                    offset1 = (total_offset + step_k_bytes_a) // 8
                    return lambda: context.ds_read2_b64(
                        dst, Vgpr(vgprs.lr_addr_a[0][0]), offset0, offset1
                    )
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
                offset1 = (offset + step_k_bytes_a) // 8
                return lambda: context.ds_read2_b64(
                    dst, Vgpr(vgprs.lr_addr_a[j][i]), offset0, offset1
                )
            dst = (
                Vgpr(row)
                if config.num_bytes_per_ds_read[0] == 4
                else VgprRange(row, config.num_bytes_per_ds_read[0] // 4)
            )
            return lambda: context.ds_read_inst(config.num_bytes_per_ds_read[0])(
                dst, Vgpr(vgprs.lr_addr_a[j][i]), offset
            )

        def make_lr_b_read(row, j, i, offset, sub_half: Optional[int] = None):
            if getattr(config, "single_lds_base", False):
                vwb = getattr(config, "vwb", 1)
                if not config.trans_b:
                    col_step = (
                        ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb))
                        if vwb > 1
                        else (j * config.wave_group[1] * config.mfma[1])
                    )
                    static_offset = col_step * stride_lds_elem_b * datatype_size(config.b_type)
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
                        return lambda: context.ds_read_b64(
                            dst, Vgpr(vgprs.lr_addr_b[0][0]), total_offset + half * 8
                        )
                    dst = VgprRange(row, 4)
                    return lambda: context.ds_read_b128(
                        dst, Vgpr(vgprs.lr_addr_b[0][0]), total_offset
                    )
                elif config.vector_ds_read:
                    dst = VgprRange(row, 4)
                    offset0 = total_offset // 8
                    offset1 = (total_offset + step_k_bytes_b) // 8
                    return lambda: context.ds_read2_b64(
                        dst, Vgpr(vgprs.lr_addr_b[0][0]), offset0, offset1
                    )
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
                offset1 = (offset + step_k_bytes_b) // 8
                return lambda: context.ds_read2_b64(
                    dst, Vgpr(vgprs.lr_addr_b[j][i]), offset0, offset1
                )
            dst = (
                Vgpr(row)
                if config.num_bytes_per_ds_read[1] == 4
                else VgprRange(row, config.num_bytes_per_ds_read[1] // 4)
            )
            return lambda: context.ds_read_inst(config.num_bytes_per_ds_read[1])(
                dst, Vgpr(vgprs.lr_addr_b[j][i]), offset
            )

        def lr_a(k: int):
            if getattr(config, "direct_to_vgpr_a", False):
                return
            nonlocal unrolled_lr_offset_a
            for j, col in enumerate(vgprs.valu_a[k]):
                for i, row in enumerate(col):
                    make_lr_a_read(row, j, i, unrolled_lr_offset_a)()
            if config.vector_ds_read:
                unrolled_lr_offset_a += 2 * step_k_bytes_a
            elif not config.trans_a:
                unrolled_lr_offset_a += (
                    config.mfma[3]
                    * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                    * datatype_size(config.a_type)
                )
            else:
                unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)

        def lr_a_row0(k: int):
            if getattr(config, "direct_to_vgpr_a", False):
                return
            nonlocal unrolled_lr_offset_a
            if len(vgprs.valu_a[k]) > 0 and len(vgprs.valu_a[k][0]) > 0:
                row = vgprs.valu_a[k][0][0]
                make_lr_a_read(row, 0, 0, unrolled_lr_offset_a)()
            if config.vector_ds_read:
                unrolled_lr_offset_a += 2 * step_k_bytes_a
            elif not config.trans_a:
                unrolled_lr_offset_a += (
                    config.mfma[3]
                    * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                    * datatype_size(config.a_type)
                )
            else:
                unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)

        def lr_b(k: int):
            nonlocal unrolled_lr_offset_b
            for j, col in enumerate(vgprs.valu_b[k]):
                for i, row in enumerate(col):
                    make_lr_b_read(row, j, i, unrolled_lr_offset_b)()
            if getattr(config, "direct_to_vgpr_a", False) and not getattr(config, "ds_read_b128", False):
                unrolled_lr_offset_b += 8
            elif config.vector_ds_read:
                unrolled_lr_offset_b += 2 * step_k_bytes_b
            elif not config.trans_b:
                unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
            else:
                unrolled_lr_offset_b += (
                    config.mfma[3]
                    * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                    * datatype_size(config.b_type)
                )

        def lr_b_col0(k: int):
            nonlocal unrolled_lr_offset_b
            if len(vgprs.valu_b[k]) > 0:
                col = vgprs.valu_b[k][0]
                j = 0
                for i, row in enumerate(col):
                    make_lr_b_read(row, j, i, unrolled_lr_offset_b)()
            if config.vector_ds_read:
                unrolled_lr_offset_b += 2 * step_k_bytes_b
            elif not config.trans_b:
                unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
            else:
                unrolled_lr_offset_b += (
                    config.mfma[3]
                    * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                    * datatype_size(config.b_type)
                )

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

        def lr_a_gen(k: int):
            if getattr(config, "direct_to_vgpr_a", False):
                return
            nonlocal unrolled_lr_offset_a
            for j, col in enumerate(vgprs.valu_a[k]):
                for i, row in enumerate(col):
                    yield make_lr_a_read(row, j, i, unrolled_lr_offset_a)
            if config.vector_ds_read:
                unrolled_lr_offset_a += 2 * step_k_bytes_a
            elif not config.trans_a:
                unrolled_lr_offset_a += (
                    config.mfma[3]
                    * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                    * datatype_size(config.a_type)
                )
            else:
                unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)

        def lr_b_gen(k: int):
            nonlocal unrolled_lr_offset_b
            for j, col in enumerate(vgprs.valu_b[k]):
                for i, row in enumerate(col):
                    yield make_lr_b_read(row, j, i, unrolled_lr_offset_b)
            if config.vector_ds_read:
                unrolled_lr_offset_b += 2 * step_k_bytes_b
            elif not config.trans_b:
                unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
            else:
                unrolled_lr_offset_b += (
                    config.mfma[3]
                    * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                    * datatype_size(config.b_type)
                )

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

        def swap_lds_addr():
            if config.single_buffer_lds:
                return
            context.comment("dynamic swap lds read and write addresses")
            N = 2 if getattr(config, "direct_to_vgpr_a", False) else (config.vmem_stage + 1)
            offset = config.lds_swap_offset_bytes

            if N == 2:
                context.s_sub_i32(Sgpr(sgprs.lds_read_diff), 0, Sgpr(sgprs.lds_read_diff))
                context.s_sub_i32(Sgpr(sgprs.lds_write_diff), 0, Sgpr(sgprs.lds_write_diff))
            else:
                # 1. Update Read pointer and diff
                context.s_add_i32(Sgpr(sgprs.lds_read_ptr), Sgpr(sgprs.lds_read_ptr), 1)
                context.s_cmp_eq_u32(Sgpr(sgprs.lds_read_ptr), N)
                context.s_mov_b32(Sgpr(sgprs.lds_read_diff), offset)
                context.s_cselect_b32(Sgpr(sgprs.lds_read_diff), -(N - 1) * offset, Sgpr(sgprs.lds_read_diff))
                context.s_cselect_b32(Sgpr(sgprs.lds_read_ptr), 0, Sgpr(sgprs.lds_read_ptr))

                # 2. Update Write pointer and diff
                context.s_add_i32(Sgpr(sgprs.lds_write_ptr), Sgpr(sgprs.lds_write_ptr), 1)
                context.s_cmp_eq_u32(Sgpr(sgprs.lds_write_ptr), N)
                context.s_mov_b32(Sgpr(sgprs.lds_write_diff), offset)
                context.s_cselect_b32(Sgpr(sgprs.lds_write_diff), -(N - 1) * offset, Sgpr(sgprs.lds_write_diff))
                context.s_cselect_b32(Sgpr(sgprs.lds_write_ptr), 0, Sgpr(sgprs.lds_write_ptr))

            # 3. Apply Read difference to lr_addr_a/lr_addr_b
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

            # 4. Apply Write difference to lw_addr_a/lw_addr_b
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
            nonlocal unrolled_lr_offset_a
            for j, col in enumerate(vgprs.valu_a[k]):
                for i, row in enumerate(col):
                    fn = make_lr_a_read(row, j, i, unrolled_lr_offset_a)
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
                unrolled_lr_offset_a += 2 * step_k_bytes_a
            elif not config.trans_a:
                unrolled_lr_offset_a += (
                    config.mfma[3]
                    * (config.tile_size[0] + config.lds_pad_bytes[0] // datatype_size(config.a_type))
                    * datatype_size(config.a_type)
                )
            else:
                unrolled_lr_offset_a += config.mfma[3] * datatype_size(config.a_type)
            return nodes

        def make_lr_nodes_b(k: int, u: int, g_buf: int, lds_buf_idx: Optional[int] = None, sub_half: Optional[int] = None):
            nodes = []
            nonlocal unrolled_lr_offset_b
            if getattr(config, "direct_to_vgpr_a", False) and not config.single_buffer_lds and lds_buf_idx is not None:
                buf_offset = lds_buf_idx * config.lds_swap_offset_bytes
                if getattr(config, "ds_read_b128", False):
                    curr_offset = buf_offset + (2 * step_k_bytes_b if k == 1 else 0)
                else:
                    curr_offset = buf_offset + unrolled_lr_offset_b
            else:
                curr_offset = unrolled_lr_offset_b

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
                unrolled_lr_offset_b += 8
            elif config.vector_ds_read:
                unrolled_lr_offset_b += 2 * step_k_bytes_b
            elif not config.trans_b:
                unrolled_lr_offset_b += config.mfma[3] * datatype_size(config.b_type)
            else:
                unrolled_lr_offset_b += (
                    config.mfma[3]
                    * (config.tile_size[1] + config.lds_pad_bytes[1] // datatype_size(config.b_type))
                    * datatype_size(config.b_type)
                )
            return nodes

        def emit_dtva_last_loop(comp_base: int, lds_buf_idx: int = 0):
            nonlocal unrolled_lr_offset_b
            if getattr(config, "ds_read_b128", False):
                unrolled_lr_offset_b = 2 * step_k_bytes_b if config.vector_ds_read else 0
            else:
                unrolled_lr_offset_b = 64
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
            nonlocal plr_buf_idx, unrolled_lr_offset_a, unrolled_lr_offset_b
            context.comment(f"--- Loop Iteration (lw_buf_idx = {lw_buf_idx}, gl_buf_idx = {gl_buf_idx}) ---")
            if not is_cross_plr:
                unrolled_lr_offset_a, unrolled_lr_offset_b = (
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
                        unrolled_lr_offset_a, unrolled_lr_offset_b = (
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
                                    unrolled_lr_offset_b = 64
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
                                    unrolled_lr_offset_b = 0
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
                                unrolled_lr_offset_a, unrolled_lr_offset_b = (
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
            unrolled_lr_offset_a, unrolled_lr_offset_b = (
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
