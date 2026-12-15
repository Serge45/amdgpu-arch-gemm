from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional
import math

from generator.isa import (
    AccVgpr,
    FunctionMeta,
    GpuContext,
    Sgpr,
    SgprRange,
)
from generator.config import (
    GemmOptimizations,
    GemmSolutionConfig,
    datatype_size,
    get_magic_u32,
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
    wg_id_z: int
    sk_pid: int
    sk_iter: int
    sk_iter_end: int
    sk_k_tiles: int
    sk_k_tile_start: int
    sk_k_tile_end: int
    sk_dp_idx: int
    sk_total_tiles: int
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


@dataclass
class KernelState:
    """Shared state passed across prologue, memory_ops, mainloop, and epilogue."""
    context: GpuContext
    name: str
    arch: str
    config: GemmSolutionConfig
    opt: GemmOptimizations
    meta: FunctionMeta
    sgprs: SgprAlloc
    vgprs: VgprAlloc
    agprs: AgprAlloc
    alloc_tmp_sgpr: Callable
    alloc_tmp_vgpr: Callable
    lbl: Callable[[str], str]

    def register_summary(self) -> Dict[str, int]:
        """Return a summary of allocated and peak SGPR/VGPR/AGPR counts."""
        return {
            "sgpr_count": self.context.sgpr_counter,
            "vgpr_count": self.context.vgpr_counter,
            "agpr_count": self.context.agpr_counter,
            "max_sgpr": self.context.max_sgpr,
            "max_vgpr": self.context.max_vgpr,
        }


def sgpr_alloc(meta: FunctionMeta) -> SgprAlloc:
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
        mapped_k_idx=32,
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
        wg_id_z=end_arg + 6,
        sk_pid=end_arg + 7,
        sk_iter=end_arg + 8,
        sk_iter_end=end_arg + 9,
        sk_k_tiles=end_arg + 10,
        sk_k_tile_start=end_arg + 11,
        sk_k_tile_end=end_arg + 12,
        sk_dp_idx=end_arg + 13,
        sk_total_tiles=end_arg + 14,
        end=end_arg + 15,
    )


def vgpr_alloc(config: GemmSolutionConfig, opt: GemmOptimizations) -> VgprAlloc:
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

    num_gl_buffers = max(2, config.vmem_stage + 1)
    if config.direct_to_vgpr_a:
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
    if config.direct_to_vgpr_a:
        num_gl_b_buffers = 1 if config.single_buffer_lds else 2
    else:
        num_gl_b_buffers = num_gl_buffers
    for _ in range(num_gl_b_buffers):
        if (glvw_num_vgpr_b := (glvw_bytes_b // 4)) > 1:
            vgpr_counter = (vgpr_counter + 1) // 2 * 2
        gl_data_b.append(gl_read_data(num_loads_b_0, num_loads_b_1, glvw_num_vgpr_b))

    gl_voffset_b = gl_read_data(num_loads_b_0, num_loads_b_1, 1)
    if config.direct_to_vgpr_a:
        lw_base_b = gl_read_data(1, 1, 1)[0][0]
        lw_voffset_b = [[lw_base_b] for _ in range(num_loads_b_1)]
    else:
        lw_voffset_b = gl_read_data(num_loads_b_0, num_loads_b_1, 1)

    if not config.direct_to_vgpr_a:
        if config.single_lds_base:
            base_addr_a = gl_read_data(1, 1, 1)[0][0]
            base_addr_b = gl_read_data(1, 1, 1)[0][0]
            lr_addr_a = [[base_addr_a for _ in range(config.wave_tiling[0])]]
            lr_addr_b = [[base_addr_b] for _ in range(config.wave_tiling[1])]
        else:
            lr_addr_a = gl_read_data(config.wave_tiling[0], 1, 1)
            lr_addr_b = gl_read_data(1, config.wave_tiling[1], 1)
    else:
        if config.single_lds_base:
            base_addr_b = gl_read_data(1, 1, 1)[0][0]
            lr_addr_b = [[base_addr_b] for _ in range(config.wave_tiling[1])]
        else:
            lr_addr_b = gl_read_data(1, config.wave_tiling[1], 1)

    valu_num_vgpr_b = config.num_bytes_per_ds_read[1] // 4
    v_perm_a = None
    if config.direct_to_vgpr_a and not config.trans_a:
        valu_num_vgpr_a = max(1, config.wave_tiling[0] // 2)
        num_valu_a_buffers = 8
        valu_a = []
        for _ in range(num_valu_a_buffers):
            if valu_num_vgpr_a >= 4:
                vgpr_counter = (vgpr_counter + 3) // 4 * 4
            elif valu_num_vgpr_a > 1:
                vgpr_counter = (vgpr_counter + 1) // 2 * 2
            valu_a.append(gl_read_data(4, 1, valu_num_vgpr_a))
        v_perm_a = gl_read_data(config.wave_tiling[0], 1, 2)
    elif config.direct_to_vgpr_a:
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

    num_valu_b_buffers = 4 if config.direct_to_vgpr_a and not config.ds_read_b128 else (2 if config.vector_ds_read else (opt.plr + 1))
    valu_b = []
    for _ in range(num_valu_b_buffers):
        if valu_num_vgpr_b >= 4:
            vgpr_counter = (vgpr_counter + 3) // 4 * 4
        elif valu_num_vgpr_b > 1:
            vgpr_counter = (vgpr_counter + 1) // 2 * 2
        valu_b.append(gl_read_data(1, config.wave_tiling[1], valu_num_vgpr_b))

    # release unused vgprs
    vgpr_counter = mac_vgpr_start

    num_agpr_per_thread = config.mfma[0] * config.mfma[1] // config.wavefront_size
    single_set = (opt.gw > 0)
    valu_c = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], num_agpr_per_thread, single_set)
    valu_d = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], num_agpr_per_thread, single_set)

    gl_voffset_c = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], 1, single_set)
    gw_voffset_d = gl_read_data(config.wave_tiling[0], config.wave_tiling[1], 1, single_set)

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


def agpr_alloc(config: GemmSolutionConfig) -> AgprAlloc:
    num_reg_per_thread = config.mfma[0] * config.mfma[1] // config.wavefront_size
    if config.direct_to_vgpr_a and not config.trans_a:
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


def emit_prologue(state: KernelState, gemm_config: GemmSolutionConfig) -> None:
    """Emit kernarg loading, WGM/XCC workgroup mapping, SRD A/B setup, global offsets, and AGPR zeroing."""
    context = state.context
    config = state.config
    opt = state.opt
    meta = state.meta
    sgprs = state.sgprs
    agprs = state.agprs
    alloc_tmp_sgpr = state.alloc_tmp_sgpr
    lbl = state.lbl

    context.sgpr_counter = max(context.sgpr_counter, sgprs.end)
    context.s_mov_b32(Sgpr(sgprs.wg_id_z), Sgpr(4))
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

    has_sk = meta.argument_num_sgpr >= 26
    if has_sk:
        context.s_mov_b32(Sgpr(sgprs.sk_pid), Sgpr(sgprs.wg_id_x))
        context.s_cmp_gt_u32(Sgpr(sgprs.kern_args + 25), 0)
        context.s_cbranch_scc0(lbl("sk_normal_entry"))

        context.comment("Stream-K persistent initialization")
        log2_dk = int(math.log2(config.depth_k))
        context.s_add_i32(Sgpr(sgprs.sk_k_tiles), Sgpr(sgprs.kern_args + 10), config.depth_k - 1)
        context.s_lshr_b32(Sgpr(sgprs.sk_k_tiles), Sgpr(sgprs.sk_k_tiles), log2_dk)
        context.s_mul_i32(
            Sgpr(sgprs.sk_total_tiles),
            Sgpr(sgprs.kern_args + 17),
            Sgpr(sgprs.kern_args + 18),
        )
        with alloc_tmp_sgpr(4) as stmp_quad:
            s_total_iters, s_q, s_rem, stmp = stmp_quad.split(1)
            context.s_mul_i32(s_total_iters, Sgpr(sgprs.kern_args + 24), Sgpr(sgprs.sk_k_tiles))
            context.s_div_u32(
                s_q,
                s_rem,
                s_total_iters,
                Sgpr(sgprs.kern_args + 25),
                label_prefix=lbl("sk_init_div_"),
            )
            context.s_mul_i32(Sgpr(sgprs.sk_iter), Sgpr(sgprs.sk_pid), s_q)
            context.s_cmp_lt_u32(Sgpr(sgprs.sk_pid), s_rem)
            context.s_cselect_b32(stmp, Sgpr(sgprs.sk_pid), s_rem)
            context.s_add_i32(Sgpr(sgprs.sk_iter), Sgpr(sgprs.sk_iter), stmp)

            context.s_cmp_lt_u32(Sgpr(sgprs.sk_pid), s_rem)
            context.s_cselect_b32(stmp, 1, 0)
            context.s_add_i32(s_q, s_q, stmp)
            context.s_add_i32(Sgpr(sgprs.sk_iter_end), Sgpr(sgprs.sk_iter), s_q)
            context.s_add_i32(Sgpr(sgprs.sk_dp_idx), Sgpr(sgprs.kern_args + 24), Sgpr(sgprs.sk_pid))

        sk_wgm = opt.wgm if opt.wgm > 1 else config.wgm

        def _emit_sk_tile_to_wg(s_tile_reg: Sgpr, pfx: str) -> None:
            if sk_wgm > 1 and (sk_wgm & (sk_wgm - 1)) == 0:
                log_wgm = int(math.log2(sk_wgm))
                with alloc_tmp_sgpr(4) as wgm_quad:
                    s_full_cols, s_limit, s_tmp0, s_tmp1 = wgm_quad.split(1)
                    context.s_lshr_b32(s_full_cols, Sgpr(sgprs.kern_args + 17), log_wgm)
                    context.s_lshl_b32(s_full_cols, s_full_cols, log_wgm)
                    context.s_mul_i32(s_limit, s_full_cols, Sgpr(sgprs.kern_args + 18))
                    context.s_cmp_lt_u32(s_tile_reg, s_limit)
                    context.s_cbranch_scc0(lbl(f"{pfx}_rem_strip"))

                    context.s_lshr_b32(s_tmp0, s_tile_reg, log_wgm)
                    context.s_and_b32(s_tmp1, s_tile_reg, sk_wgm - 1)
                    context.s_div_u32(
                        s_full_cols,
                        Sgpr(sgprs.wg_id_y),
                        s_tmp0,
                        Sgpr(sgprs.kern_args + 18),
                        label_prefix=lbl(f"{pfx}_wgm_div_"),
                    )
                    context.s_lshl_b32(s_full_cols, s_full_cols, log_wgm)
                    context.s_add_i32(Sgpr(sgprs.wg_id_x), s_full_cols, s_tmp1)
                    context.s_branch(lbl(f"{pfx}_wgm_done"))

                    context.label(lbl(f"{pfx}_rem_strip"))
                    context.s_sub_i32(s_tmp0, s_tile_reg, s_limit)
                    context.s_sub_i32(s_tmp1, Sgpr(sgprs.kern_args + 17), s_full_cols)
                    context.s_div_u32(
                        Sgpr(sgprs.wg_id_y),
                        s_limit,
                        s_tmp0,
                        s_tmp1,
                        label_prefix=lbl(f"{pfx}_rem_div_"),
                    )
                    context.s_add_i32(Sgpr(sgprs.wg_id_x), s_full_cols, s_limit)
                    context.label(lbl(f"{pfx}_wgm_done"))
            else:
                context.s_div_u32(
                    Sgpr(sgprs.wg_id_y),
                    Sgpr(sgprs.wg_id_x),
                    s_tile_reg,
                    Sgpr(sgprs.kern_args + 17),
                    label_prefix=lbl(f"{pfx}_div_"),
                )

        context.label(lbl("sk_tile_fetch"))
        context.s_cmp_lt_u32(Sgpr(sgprs.sk_iter), Sgpr(sgprs.sk_iter_end))
        context.s_cbranch_scc0(lbl("sk_dp_fetch"))
        with alloc_tmp_sgpr(4) as stmp_quad:
            s_tile, s_rem_this, s_avail, stmp = stmp_quad.split(1)
            context.s_div_u32(
                s_tile,
                Sgpr(sgprs.sk_k_tile_start),
                Sgpr(sgprs.sk_iter),
                Sgpr(sgprs.sk_k_tiles),
                label_prefix=lbl("sk_iter_div_"),
            )
            context.s_sub_i32(s_rem_this, Sgpr(sgprs.sk_iter_end), Sgpr(sgprs.sk_iter))
            context.s_sub_i32(s_avail, Sgpr(sgprs.sk_k_tiles), Sgpr(sgprs.sk_k_tile_start))
            context.s_cmp_lt_u32(s_avail, s_rem_this)
            context.s_cselect_b32(stmp, s_avail, s_rem_this)
            context.s_add_i32(Sgpr(sgprs.sk_k_tile_end), Sgpr(sgprs.sk_k_tile_start), stmp)
            context.s_add_i32(Sgpr(sgprs.sk_iter), Sgpr(sgprs.sk_iter), stmp)
            _emit_sk_tile_to_wg(s_tile, "sk_tile")
        context.s_branch(lbl("sk_tile_dispatch"))

        context.label(lbl("sk_dp_fetch"))
        context.s_cmp_lt_u32(Sgpr(sgprs.sk_dp_idx), Sgpr(sgprs.sk_total_tiles))
        context.s_cbranch_scc0(lbl("sk_all_done"))
        with alloc_tmp_sgpr(1) as s_tile:
            context.s_mov_b32(s_tile, Sgpr(sgprs.sk_dp_idx))
            context.s_add_i32(Sgpr(sgprs.sk_dp_idx), Sgpr(sgprs.sk_dp_idx), Sgpr(sgprs.kern_args + 25))
            context.s_mov_b32(Sgpr(sgprs.sk_k_tile_start), 0)
            context.s_mov_b32(Sgpr(sgprs.sk_k_tile_end), Sgpr(sgprs.sk_k_tiles))
            _emit_sk_tile_to_wg(s_tile, "sk_dp")
        context.s_branch(lbl("sk_tile_dispatch"))

        context.label(lbl("sk_all_done"))
        context.s_endpgm()

        context.label(lbl("sk_normal_entry"))

    wgm_xcc = getattr(opt, "wgm_xcc", config.wgm_xcc)
    target_wgm = opt.wgm if opt.wgm > 1 else (wgm_xcc if wgm_xcc > 1 else 1)
    if target_wgm > 1 or wgm_xcc > 1:
        context.label(lbl("wgm_remap_beg"))
        num_workgroups_x = sgprs.kern_args + 17
        num_workgroups_y = sgprs.kern_args + 18
        if wgm_xcc > 1:
            with alloc_tmp_sgpr(8) as stmps:
                s_1d, s_total_wg, s_lim, s_q, s_r, s_57, s_stride, stmp = stmps.split()
                context.s_mul_i32(s_1d, Sgpr(sgprs.wg_id_y), Sgpr(num_workgroups_x))
                context.s_add_i32(s_1d, s_1d, Sgpr(sgprs.wg_id_x))

                context.s_mul_i32(s_total_wg, Sgpr(num_workgroups_x), Sgpr(num_workgroups_y))

                xccg = wgm_xcc * 38 if wgm_xcc <= 8 else wgm_xcc
                magic_m = get_magic_u32(xccg)
                effective_wgm = target_wgm if (target_wgm & (target_wgm - 1)) == 0 and target_wgm > 1 else 8
                log2_wgm = int(math.log2(effective_wgm))

                context.s_lshr_b32(s_lim, s_total_wg, log2_wgm)
                context.s_lshl_b32(s_lim, s_lim, log2_wgm)
                context.s_cmp_ge_u32(s_1d, s_lim)
                context.s_cbranch_scc1(lbl("wgmxcc_skip"))

                context.s_mul_hi_u32(s_q, s_1d, magic_m)
                context.s_mul_i32(stmp, s_q, xccg)
                context.s_sub_i32(s_r, s_1d, stmp)

                context.s_lshr_b32(s_57, s_r, log2_wgm)
                context.s_add_i32(s_57, stmp, s_57)

                context.s_mul_hi_u32(s_stride, s_total_wg, magic_m)
                context.s_mul_i32(s_stride, s_stride, xccg)
                context.s_sub_i32(stmp, s_total_wg, s_stride)
                context.s_cmp_ge_u32(s_1d, s_stride)
                context.s_cselect_b32(s_stride, stmp, xccg)

                context.s_lshr_b32(s_stride, s_stride, log2_wgm)
                context.s_and_b32(stmp, s_1d, effective_wgm - 1)
                context.s_mul_i32(stmp, s_stride, stmp)
                context.s_add_i32(s_1d, s_57, stmp)

                context.label(lbl("wgmxcc_skip"))
                context.s_div_u32(Sgpr(sgprs.wg_id_y), Sgpr(sgprs.wg_id_x), s_1d, Sgpr(num_workgroups_x), label_prefix=lbl("wgmxcc_div_"))
        else:
            with alloc_tmp_sgpr(8) as stmps:
                s_1d, s_w, s_q, s_rem, s_macro_col, s_wgm_eff, s_log_wgm, stmp = stmps.split()
                context.s_mul_i32(s_1d, Sgpr(sgprs.wg_id_y), Sgpr(num_workgroups_x))
                context.s_add_i32(s_1d, s_1d, Sgpr(sgprs.wg_id_x))

                assert (target_wgm & (target_wgm - 1)) == 0, f"WGM must be a power of 2, got {target_wgm}"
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

                context.s_cmp_eq_u32(s_wgm_eff, 1)
                context.s_cbranch_scc1(lbl("wgm_fallback_2d"))

                context.s_lshr_b32(s_w, Sgpr(num_workgroups_x), s_log_wgm)
                context.s_lshl_b32(s_w, s_w, s_log_wgm)
                context.s_mul_i32(stmp, s_w, Sgpr(num_workgroups_y))
                context.s_cmp_lt_u32(s_1d, stmp)
                context.s_cbranch_scc0(lbl("wgm_rem_strip"))

                context.s_sub_i32(stmp, s_wgm_eff, 1)
                context.s_and_b32(s_rem, s_1d, stmp)
                context.s_lshr_b32(s_q, s_1d, s_log_wgm)
                context.s_div_u32(s_macro_col, Sgpr(sgprs.wg_id_y), s_q, Sgpr(num_workgroups_y), label_prefix=lbl("wgm_div_"))
                context.s_lshl_b32(stmp, s_macro_col, s_log_wgm)
                context.s_add_i32(Sgpr(sgprs.wg_id_x), s_rem, stmp)
                context.s_branch(lbl("wgm_remap_end"))

                context.label(lbl("wgm_rem_strip"))
                context.s_sub_i32(s_q, s_1d, stmp)
                context.s_sub_i32(s_rem, Sgpr(num_workgroups_x), s_w)
                context.s_div_u32(Sgpr(sgprs.wg_id_y), s_macro_col, s_q, s_rem, label_prefix=lbl("wgm_rem_div_"))
                context.s_add_i32(Sgpr(sgprs.wg_id_x), s_w, s_macro_col)
                context.s_branch(lbl("wgm_remap_end"))

                context.label(lbl("wgm_fallback_2d"))
                context.s_div_u32(Sgpr(sgprs.wg_id_y), Sgpr(sgprs.wg_id_x), s_1d, Sgpr(num_workgroups_x), label_prefix=lbl("wgm_fallback_div_"))
        context.label(lbl("wgm_remap_end"))

    if has_sk:
        context.label(lbl("sk_tile_dispatch"))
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

    # Edge Tile Shifting: clamp boundary WG row_idx/col_idx to [0, M-tile_M] / [0, N-tile_N]
    # when safe (beta == 0 or out-of-place C != D), so boundary WGs use the full-speed
    # vectorized mainloop and epilogue instead of _emit_epilogue_edge().
    context.comment("Edge Tile Shifting (clamp boundary row_idx/col_idx when beta==0 or C!=D)")
    with alloc_tmp_sgpr(2) as stmp_pair:
        stmp0, stmp1 = stmp_pair.split(1)
        context.s_and_b32(stmp0, Sgpr(sgprs.kern_args + 16), 0x7FFFFFFF)
        context.s_cmp_eq_u32(stmp0, 0)
        context.s_cbranch_scc1(lbl("edge_shift_do"))
        context.s_cmp_eq_u32(Sgpr(sgprs.kern_args + 4), Sgpr(sgprs.kern_args + 6))
        context.s_cbranch_scc0(lbl("edge_shift_do"))
        context.s_cmp_eq_u32(Sgpr(sgprs.kern_args + 5), Sgpr(sgprs.kern_args + 7))
        context.s_cbranch_scc1(lbl("edge_shift_skip"))

        context.label(lbl("edge_shift_do"))
        context.s_cmp_ge_u32(Sgpr(sgprs.m), config.tile_size[0])
        context.s_cbranch_scc0(lbl("edge_shift_skip_m"))
        context.s_add_i32(stmp0, Sgpr(sgprs.row_idx), config.tile_size[0])
        context.s_sub_i32(stmp1, Sgpr(sgprs.m), config.tile_size[0])
        context.s_cmp_gt_u32(stmp0, Sgpr(sgprs.m))
        context.s_cselect_b32(Sgpr(sgprs.row_idx), stmp1, Sgpr(sgprs.row_idx))
        context.label(lbl("edge_shift_skip_m"))

        context.s_cmp_ge_u32(Sgpr(sgprs.n), config.tile_size[1])
        context.s_cbranch_scc0(lbl("edge_shift_skip"))
        context.s_add_i32(stmp0, Sgpr(sgprs.col_idx), config.tile_size[1])
        context.s_sub_i32(stmp1, Sgpr(sgprs.n), config.tile_size[1])
        context.s_cmp_gt_u32(stmp0, Sgpr(sgprs.n))
        context.s_cselect_b32(Sgpr(sgprs.col_idx), stmp1, Sgpr(sgprs.col_idx))
        context.label(lbl("edge_shift_skip"))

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

    if config.direct_to_vgpr_a and not config.trans_a:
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

    if has_sk:
        context.s_cmp_gt_u32(Sgpr(sgprs.kern_args + 25), 0)
        context.s_cbranch_scc0(lbl("sk_slicing_skip"))
        log2_dk = int(math.log2(config.depth_k))
        context.s_lshl_b32(Sgpr(sgprs.k_idx), Sgpr(sgprs.sk_k_tile_start), log2_dk)
        with alloc_tmp_sgpr(1) as stmp:
            context.s_lshl_b32(stmp, Sgpr(sgprs.sk_k_tile_end), log2_dk)
            context.s_cmp_lt_u32(stmp, Sgpr(sgprs.k))
            context.s_cselect_b32(Sgpr(sgprs.k), stmp, Sgpr(sgprs.k))

            if config.trans_a:
                context.s_lshl_b32(stmp, Sgpr(sgprs.k_idx), bpe_log_a)
            else:
                context.s_mul_i32(stmp, Sgpr(sgprs.k_idx), Sgpr(sgprs.stride_a_1))
                context.s_lshl_b32(stmp, stmp, bpe_log_a)
            context.s_add_i32(Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a), stmp)

            if not config.trans_b:
                context.s_lshl_b32(stmp, Sgpr(sgprs.k_idx), bpe_log_b)
            else:
                context.s_mul_i32(stmp, Sgpr(sgprs.k_idx), Sgpr(sgprs.stride_b_1))
                context.s_lshl_b32(stmp, stmp, bpe_log_b)
            context.s_add_i32(Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b), stmp)

            if opt.map_k_idx:
                context.s_mov_b32(Sgpr(sgprs.gl_offset_a_base), Sgpr(sgprs.gl_offset_a))
                context.s_mov_b32(Sgpr(sgprs.gl_offset_b_base), Sgpr(sgprs.gl_offset_b))
        context.s_branch(lbl("split_k_skip"))
        context.label(lbl("sk_slicing_skip"))

    if meta.argument_num_sgpr >= 20:
        context.comment("Split-K [k_start, k_end) slicing when splitK > 1")
        context.s_cmp_gt_u32(Sgpr(sgprs.kern_args + 19), 1)
        context.s_cbranch_scc0(lbl("split_k_skip"))
        with alloc_tmp_sgpr(4) as stmp_quad:
            s_ntiles, s_q, s_rem, stmp = stmp_quad.split(1)
            log2_dk = int(math.log2(config.depth_k))
            context.s_add_i32(s_ntiles, Sgpr(sgprs.k), config.depth_k - 1)
            context.s_lshr_b32(s_ntiles, s_ntiles, log2_dk)
            context.s_div_u32(
                s_q,
                s_rem,
                s_ntiles,
                Sgpr(sgprs.kern_args + 19),
                label_prefix=lbl("splitk_div_"),
            )
            context.s_mul_i32(s_ntiles, Sgpr(sgprs.wg_id_z), s_q)
            context.s_cmp_lt_u32(Sgpr(sgprs.wg_id_z), s_rem)
            context.s_cselect_b32(stmp, Sgpr(sgprs.wg_id_z), s_rem)
            context.s_add_i32(s_ntiles, s_ntiles, stmp)
            context.s_lshl_b32(Sgpr(sgprs.k_idx), s_ntiles, log2_dk)

            context.s_cmp_lt_u32(Sgpr(sgprs.wg_id_z), s_rem)
            context.s_cselect_b32(stmp, 1, 0)
            context.s_add_i32(s_q, s_q, stmp)
            context.s_add_i32(s_ntiles, s_ntiles, s_q)
            context.s_lshl_b32(s_ntiles, s_ntiles, log2_dk)
            context.s_cmp_lt_u32(s_ntiles, Sgpr(sgprs.k))
            context.s_cselect_b32(Sgpr(sgprs.k), s_ntiles, Sgpr(sgprs.k))

            if config.trans_a:
                context.s_lshl_b32(stmp, Sgpr(sgprs.k_idx), bpe_log_a)
            else:
                context.s_mul_i32(stmp, Sgpr(sgprs.k_idx), Sgpr(sgprs.stride_a_1))
                context.s_lshl_b32(stmp, stmp, bpe_log_a)
            context.s_add_i32(Sgpr(sgprs.gl_offset_a), Sgpr(sgprs.gl_offset_a), stmp)

            if not config.trans_b:
                context.s_lshl_b32(stmp, Sgpr(sgprs.k_idx), bpe_log_b)
            else:
                context.s_mul_i32(stmp, Sgpr(sgprs.k_idx), Sgpr(sgprs.stride_b_1))
                context.s_lshl_b32(stmp, stmp, bpe_log_b)
            context.s_add_i32(Sgpr(sgprs.gl_offset_b), Sgpr(sgprs.gl_offset_b), stmp)

            if opt.map_k_idx:
                context.s_mov_b32(Sgpr(sgprs.gl_offset_a_base), Sgpr(sgprs.gl_offset_a))
                context.s_mov_b32(Sgpr(sgprs.gl_offset_b_base), Sgpr(sgprs.gl_offset_b))
        context.label(lbl("split_k_skip"))

    for col in agprs.arpgs:
        for row in col:
            for i in range(row, row + agprs.num_reg_per_thread):
                context.v_accvgpr_write_b32(AccVgpr(i), 0)
