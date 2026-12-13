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


DEFAULT_CLANG_PATH = "/opt/rocm/llvm/bin/clang++"
MAX_LDS_NUM_BYTES = 65536


class Gpr:
    gpr_type: str = None

    def __init__(self, idx: Optional[int]):
        self.index = idx

    def __str__(self):
        return f"{self.gpr_type}[{self.index}]"


class GprRange:
    gpr_type: str = None
    underlying_gpr_type = Gpr

    def __init__(self, index: int, size: int):
        self.index = index
        self.size = size

    def __str__(self):
        return f"{self.gpr_type}[{self.index}:{self.index+self.size-1}]"

    def split(self, num_comp: int=1) -> List[Gpr]:
        if num_comp > 1:
            return [type(self)(self.index + i, num_comp) for i in range(0, self.size, num_comp)]
        else:
            return [type(self).underlying_gpr_type(self.index + i) for i in range(self.size)]


class Vgpr(Gpr):
    gpr_type: str = "v"


class Sgpr(Gpr):
    gpr_type: str = "s"


class AccVgpr(Gpr):
    gpr_type: str = "acc"

class VgprRange(GprRange):
    gpr_type: str = "v"
    underlying_gpr_type = Vgpr

class SgprRange(GprRange):
    gpr_type: str = "s"
    underlying_gpr_type = Sgpr


class AccVgprRange(GprRange):
    gpr_type: str = "acc"
    underlying_gpr_type = AccVgpr


class GprPool:
    gpr_type: str = None

    def __init__(self, size: int):
        self.size = size


class VgprPool(GprPool):
    gpr_type: str = "v"

    def __init__(self, size: int):
        super().__init__(size)
        self.pool = [i for i in range(size)]


class FunctionArgument:
    def __init__(self, typename: str, name: str, offset: Optional[int], num_bytes: int):
        self.typename = typename
        self.name = name
        self.offset = offset
        self.num_bytes = num_bytes
        self.address_space = "global" if typename == "global_buffer" else None


FunctionArgumentList = List[FunctionArgument]


def iter_kern_args(args: FunctionArgumentList):
    offset = 0
    for arg in args:
        yield (arg, arg.num_bytes, offset)
        offset += arg.offset


class FunctionMeta:
    def __init__(self, name: str, args: FunctionArgumentList):
        self.name = name
        self.kernarg_segment_size = 0
        self.group_segment_fixed_size = 0
        self.private_segment_fixed_size = 0
        self.kernarg_segment_align = 8
        self.wavefront_size = 64
        self.workgroup_size = 256
        self.sgpr_count = 0
        self.vgpr_count = 0
        self.agpr_count = 0
        self.args = args

    def normalized_args(self):
        offset = 0
        ret = []

        for arg in self.args:
            ret.append(
                {
                    ".size": arg.num_bytes,
                    ".offset": offset,
                    ".value_kind": arg.typename,
                    ".name": (
                        f"{arg.name}_val"
                        if arg.name.lower() in ("y", "n", "yes", "no", "true", "false", "on", "off")
                        else arg.name
                    ),
                }
            )

            if arg.address_space:
                ret[-1][".address_space"] = arg.address_space

            offset += arg.num_bytes

        self.kernarg_segment_size = offset
        return ret

    @property
    def argument_num_bytes(self):
        return sum(arg.num_bytes for arg in self.args)

    @property
    def argument_num_sgpr(self):
        return self.argument_num_bytes // 4

    def ro_data(self):
        return f"""
.rodata
.p2align 6
.amdhsa_kernel {self.name}
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_accum_offset {max((self.vgpr_count+3)//4*4, 4)}
  .amdhsa_group_segment_fixed_size {self.group_segment_fixed_size}
  .amdhsa_next_free_vgpr {self.vgpr_count+self.agpr_count}
  .amdhsa_next_free_sgpr {self.sgpr_count}
.end_amdhsa_kernel
"""

    def to_metadata_dict(self):
        args = self.normalized_args()
        return {
            ".name": self.name,
            ".symbol": f"{self.name}.kd",
            ".kernarg_segment_size": self.kernarg_segment_size,
            ".group_segment_fixed_size": self.group_segment_fixed_size,
            ".private_segment_fixed_size": self.private_segment_fixed_size,
            ".kernarg_segment_align": self.kernarg_segment_align,
            ".wavefront_size": self.wavefront_size,
            ".max_flat_workgroup_size": self.workgroup_size,
            ".sgpr_count": self.sgpr_count,
            ".vgpr_count": self.vgpr_count,
            ".agpr_count": self.agpr_count,
            ".args": args,
        }

    def __str__(self):
        ret = {
            "amdhsa.version": [1, 1],
            "amdhsa.kernels": [self.to_metadata_dict()],
        }

        return f".amdgpu_metadata\n---\n{yaml.dump(ret)}...\n.end_amdgpu_metadata"


class MultiKernelMeta:
    def __init__(self, metas: List[FunctionMeta]):
        self.metas = metas

    def ro_data(self) -> str:
        return "\n".join(meta.ro_data() for meta in self.metas)

    def __str__(self) -> str:
        ret = {
            "amdhsa.version": [1, 1],
            "amdhsa.kernels": [m.to_metadata_dict() for m in self.metas],
        }
        return f".amdgpu_metadata\n---\n{yaml.dump(ret)}...\n.end_amdgpu_metadata"


def count_calls(f):
    def wrapper(*args, **kwargs):
        wrapper._num_calls += 1
        return f(*args, **kwargs)

    wrapper._num_calls = 0
    return wrapper


def count_gprs(f):
    def wrapper(self, *args, **kwargs):
        for arg in args:
            if isinstance(arg, Vgpr):
                self.vgpr_counter = max(self.vgpr_counter, arg.index + 1)
                self.max_vgpr = max(self.max_vgpr, self.vgpr_counter)
            elif isinstance(arg, VgprRange):
                self.vgpr_counter = max(self.vgpr_counter, arg.index + arg.size)
                self.max_vgpr = max(self.max_vgpr, self.vgpr_counter)
            elif isinstance(arg, Sgpr):
                self.sgpr_counter = max(self.sgpr_counter, arg.index + 1)
                self.max_sgpr = max(self.max_sgpr, self.sgpr_counter)
            elif isinstance(arg, SgprRange):
                self.sgpr_counter = max(self.sgpr_counter, arg.index + arg.size)
                self.max_sgpr = max(self.max_sgpr, self.sgpr_counter)
            elif isinstance(arg, AccVgpr):
                self.agpr_counter = max(self.agpr_counter, arg.index + 1)
                self.max_agpr = max(self.max_agpr, self.agpr_counter)
            elif isinstance(arg, AccVgprRange):
                self.agpr_counter = max(self.agpr_counter, arg.index + arg.size)
                self.max_agpr = max(self.max_agpr, self.agpr_counter)

        return f(self, *args, **kwargs)

    return wrapper


class GpuContext:
    def __init__(self):
        self.content = StringIO()
        self.instructions = []
        self.sgpr_counter = 0
        self.vgpr_counter = 0
        self.agpr_counter = 0
        self.max_sgpr = 0
        self.max_vgpr = 0
        self.max_agpr = 0

    @staticmethod
    def get_label_name(name: str):
        return f"label_{name}"

    def label_name(self, name: str):
        return f"label_{name}"

    def label(self, name: str):
        self.instructions.append([lambda: f"{self.label_name(name)}:"])

    def comment(self, comment: str):
        self.instructions.append([lambda: f"//{comment}"])

    @count_gprs
    def buffer_load_dword(
        self,
        dst: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self.instructions.append(
            [
                lambda: f"buffer_load_dword {str(dst)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}",
                dst,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    @count_gprs
    def buffer_load_dwordx2(
        self,
        dst: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self.instructions.append(
            [
                lambda: f"buffer_load_dwordx2 {str(dst)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}",
                dst,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    @count_gprs
    def buffer_load_dwordx4(
        self,
        dst: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self.instructions.append(
            [
                lambda: f"buffer_load_dwordx4 {str(dst)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}",
                dst,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    def buffer_load_inst(self, num_dwords: int):
        if num_dwords == 1:
            return self.buffer_load_dword
        elif num_dwords == 2:
            return self.buffer_load_dwordx2
        elif num_dwords == 4:
            return self.buffer_load_dwordx4

    @count_gprs
    def buffer_store_dword(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
        nt: bool = False,
    ):
        nt_str = " nt" if nt else ""
        self.instructions.append(
            [
                lambda: f"buffer_store_dword {str(data)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}{nt_str}",
                data,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    @count_gprs
    def buffer_store_dwordx2(
        self,
        data: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
        nt: bool = False,
    ):
        nt_str = " nt" if nt else ""
        self.instructions.append(
            [
                lambda: f"buffer_store_dwordx2 {str(data)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}{nt_str}",
                data,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    @count_gprs
    def buffer_store_dwordx4(
        self,
        data: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
        nt: bool = False,
    ):
        nt_str = " nt" if nt else ""
        self.instructions.append(
            [
                lambda: f"buffer_store_dwordx4 {str(data)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}{nt_str}",
                data,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    def buffer_store_inst(self, num_dwords: int, nt: bool = False):
        if num_dwords == 1:
            return lambda *args, **kwargs: self.buffer_store_dword(*args, **kwargs, nt=nt)
        elif num_dwords == 2:
            return lambda *args, **kwargs: self.buffer_store_dwordx2(*args, **kwargs, nt=nt)
        elif num_dwords == 4:
            return lambda *args, **kwargs: self.buffer_store_dwordx4(*args, **kwargs, nt=nt)

    @count_gprs
    def ds_write_b32(self, dst: Vgpr, vdata: Vgpr, const_offset: int):
        self.instructions.append(
            [
                lambda: f"ds_write_b32 {str(dst)}, {str(vdata)}, offset:{const_offset}",
                dst,
                vdata,
                const_offset,
            ]
        )

    @count_gprs
    def ds_write_b64(self, dst: Vgpr, vdata: VgprRange, const_offset: int):
        self.instructions.append(
            [
                lambda: f"ds_write_b64 {str(dst)}, {str(vdata)}, offset:{const_offset}",
                dst,
                vdata,
                const_offset,
            ]
        )

    @count_gprs
    def ds_write_b128(self, dst: Vgpr, vdata: VgprRange, const_offset: int):
        self.instructions.append(
            [
                lambda: f"ds_write_b128 {str(dst)}, {str(vdata)}, offset:{const_offset}",
                dst,
                vdata,
                const_offset,
            ]
        )

    def ds_write_inst(self, num_bytes):
        if num_bytes == 4:
            return self.ds_write_b32
        elif num_bytes == 8:
            return self.ds_write_b64
        elif num_bytes == 16:
            return self.ds_write_b128

    @count_gprs
    def ds_read_b32(self, dst: Vgpr, voffset: Vgpr, const_offset: int):
        self.instructions.append(
            [
                lambda: f"ds_read_b32 {str(dst)}, {str(voffset)}, offset:{const_offset}",
                dst,
                voffset,
                const_offset,
            ]
        )

    @count_gprs
    def ds_read_b64(self, dst: VgprRange, voffset: Vgpr, const_offset: int):
        self.instructions.append(
            [
                lambda: f"ds_read_b64 {str(dst)}, {str(voffset)}, offset:{const_offset}",
                dst,
                voffset,
                const_offset,
            ]
        )

    @count_gprs
    def ds_read_b128(self, dst: VgprRange, voffset: Vgpr, const_offset: int):
        self.instructions.append(
            [
                lambda: f"ds_read_b128 {str(dst)}, {str(voffset)}, offset:{const_offset}",
                dst,
                voffset,
                const_offset,
            ]
        )

    @count_gprs
    def ds_read2_b64(self, dst: VgprRange, voffset: Vgpr, offset0: int, offset1: int):
        self.instructions.append(
            [
                lambda: f"ds_read2_b64 {str(dst)}, {str(voffset)} offset0:{offset0} offset1:{offset1}",
                dst,
                voffset,
                offset0,
                offset1,
            ]
        )

    def ds_read_inst(self, num_bytes: int):
        if num_bytes == 4:
            return self.ds_read_b32
        elif num_bytes == 8:
            return self.ds_read_b64
        elif num_bytes == 16:
            return self.ds_read_b128

    @count_gprs
    def s_mov_b32(self, dst: Sgpr, src: Sgpr | int | float):
        self.instructions.append(
            [
                lambda: f"s_mov_b32 {str(dst)}, {str(src)}",
                dst,
                src,
            ]
        )

    @count_gprs
    def s_mov_b64(self, dst: SgprRange, src: SgprRange):
        self.instructions.append(
            [
                lambda: f"s_mov_b64 {str(dst)}, {str(src)}",
                dst,
                src,
            ]
        )

    @count_gprs
    def s_lshl_b32(self, dst: Sgpr, src: Sgpr, shift: int):
        self.instructions.append(
            [lambda: f"s_lshl_b32 {str(dst)}, {str(src)}, {shift}", dst, src, shift]
        )

    @count_gprs
    def s_lshr_b32(self, dst: Sgpr, src: Sgpr, shift: int):
        self.instructions.append(
            [lambda: f"s_lshr_b32 {str(dst)}, {str(src)}, {shift}", dst, src, shift]
        )

    @count_gprs
    def s_mul_i32(self, dst: Sgpr, src0: Sgpr, src1: int | Sgpr):
        self.instructions.append(
            [lambda: f"s_mul_i32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def s_mul_hi_u32(self, dst: Sgpr, src0: Sgpr, src1: int | Sgpr):
        self.instructions.append(
            [lambda: f"s_mul_hi_u32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def s_add_i32(self, dst: Sgpr, src0: Sgpr, src1: int | Sgpr):
        self.instructions.append(
            [lambda: f"s_add_i32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def s_sub_i32(self, dst: Sgpr, src0: Sgpr, src1: int | Sgpr):
        self.instructions.append(
            [lambda: f"s_sub_i32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def s_and_b32(self, dst: Sgpr, src0: Sgpr, src1: int | Sgpr):
        self.instructions.append(
            [lambda: f"s_and_b32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def s_load_dword(self, dst: Sgpr, src: SgprRange, offset: int):
        self.instructions.append(
            [lambda: f"s_load_dword {str(dst)}, {str(src)} {offset}", dst, src, offset]
        )

    @count_gprs
    def s_load_dwordx2(self, dst: SgprRange, src: SgprRange, offset: int):
        self.instructions.append(
            [
                lambda: f"s_load_dwordx2 {str(dst)}, {str(src)} {offset}",
                dst,
                src,
                offset,
            ]
        )

    @count_gprs
    def s_load_dwordx4(self, dst: SgprRange, src: SgprRange, offset: int):
        self.instructions.append(
            [
                lambda: f"s_load_dwordx4 {str(dst)}, {str(src)} {offset}",
                dst,
                src,
                offset,
            ]
        )

    @count_calls
    @count_gprs
    def s_div_u32(
        self,
        dst: Sgpr,
        remainder: Sgpr,
        dividend: Sgpr,
        divisor: Sgpr,
        label_prefix: str = "",
    ):
        pfx = label_prefix
        end_label_name = f"{pfx}s_division_end_{self.s_div_u32._num_calls}"
        self.s_mov_b32(remainder, 0)
        self.s_cmp_eq_u32(dividend, divisor)
        self.s_cselect_b32(dst, 1, 0)
        self.s_cbranch_scc1(end_label_name)
        self.s_cmp_lt_u32(dividend, divisor)
        self.s_cselect_b32(dst, 0, 1)
        self.s_mov_b32(remainder, dividend)
        self.s_cbranch_scc1(end_label_name)
        div_beg_label_name = f"{pfx}s_division_shift_{self.s_div_u32._num_calls}"
        div_end_label_name = f"{pfx}s_division_shift_end_{self.s_div_u32._num_calls}"
        self.s_mov_b32(remainder, divisor)

        self.label(div_beg_label_name)
        self.s_cmp_lt_u32(dividend, remainder)
        self.s_cbranch_scc1(div_end_label_name)
        self.s_lshl_b32(dst, dst, 1)
        self.s_lshl_b32(remainder, remainder, 1)
        self.s_branch(div_beg_label_name)
        self.label(div_end_label_name)

        div_beg_sub_label_name = f"{pfx}s_division_sub_{self.s_div_u32._num_calls}"
        div_end_sub_label_name = f"{pfx}s_division_sub_end_{self.s_div_u32._num_calls}"
        self.label(div_beg_sub_label_name)
        self.s_cmp_le_u32(remainder, dividend)
        self.s_cbranch_scc1(div_end_sub_label_name)
        self.s_sub_i32(remainder, remainder, divisor)
        self.s_sub_i32(dst, dst, 1)
        self.s_branch(div_beg_sub_label_name)
        self.label(div_end_sub_label_name)
        self.s_sub_i32(remainder, dividend, remainder)
        self.label(end_label_name)

    @count_gprs
    def s_cmp_lt_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        self.instructions.append(
            [lambda: f"s_cmp_lt_u32 {str(lhs)}, {str(rhs)}", lhs, rhs]
        )

    @count_gprs
    def s_cmp_le_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        self.instructions.append(
            [lambda: f"s_cmp_le_u32 {str(lhs)}, {str(rhs)}", lhs, rhs]
        )

    @count_gprs
    def s_cmp_eq_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        self.instructions.append(
            [lambda: f"s_cmp_eq_u32 {str(lhs)}, {str(rhs)}", lhs, rhs]
        )

    @count_gprs
    def s_cmp_ge_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        self.instructions.append(
            [lambda: f"s_cmp_ge_u32 {str(lhs)}, {str(rhs)}", lhs, rhs]
        )

    @count_gprs
    def s_cmp_gt_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        self.instructions.append(
            [lambda: f"s_cmp_gt_u32 {str(lhs)}, {str(rhs)}", lhs, rhs]
        )

    @count_gprs
    def s_cselect_b32(self, dst: Sgpr, lhs: Sgpr | int, rhs: Sgpr | int):
        self.instructions.append(
            [lambda: f"s_cselect_b32 {str(dst)}, {str(lhs)}, {str(rhs)}", dst, lhs, rhs]
        )

    @count_gprs
    def s_memrealtime(self, dst: SgprRange):
        assert dst.size == 2
        self.instructions.append([lambda: f"s_memrealtime {str(dst)}", dst])

    def s_waitcnt(self, vmcnt: int = None, lgkmcnt: int = None):
        assert (vmcnt, lgkmcnt) != (None, None)

        if lgkmcnt is not None:
            lgkmcnt = min(lgkmcnt, 15)

        def impl():
            args = []

            if vmcnt is not None:
                args.append(f"vmcnt({vmcnt})")

            if lgkmcnt is not None:
                args.append(f"lgkmcnt({lgkmcnt})")

            return " ".join(
                [
                    "s_waitcnt",
                ]
                + args
            )

        self.instructions.append([impl, vmcnt, lgkmcnt])

    def s_cbranch_scc1(self, name: str):
        self.instructions.append([lambda: f"s_cbranch_scc1 {self.label_name(name)}", name])

    def s_cbranch_scc0(self, name: str):
        self.instructions.append([lambda: f"s_cbranch_scc0 {self.label_name(name)}", name])

    def s_branch(self, name: str):
        self.instructions.append([lambda: f"s_branch {self.label_name(name)}", name])

    def s_barrier(self):
        self.instructions.append([lambda: "s_barrier"])

    def s_setprio(self, prio: int):
        assert 0 <= prio <= 3, f"s_setprio priority must be in [0, 3], got {prio}"
        self.instructions.append([lambda: f"s_setprio {prio}", prio])

    def s_endpgm(self):
        self.instructions.append([lambda: "s_endpgm"])

    @count_gprs
    def v_mov_b32(self, dst: Vgpr, src: Sgpr | Vgpr | int | float):
        self.instructions.append(
            [lambda: f"v_mov_b32 {str(dst)}, {str(src)}", dst, src]
        )

    @count_gprs
    def v_and_b32(
        self, dst: Vgpr, src0: Vgpr | int | float, src1: Sgpr | Vgpr | int | float
    ):
        self.instructions.append(
            [lambda: f"v_and_b32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def v_or_b32(
        self, dst: Vgpr, src0: Vgpr | int | float, src1: Sgpr | Vgpr | int | float
    ):
        self.instructions.append(
            [lambda: f"v_or_b32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def v_add_u32(self, dst: Vgpr, src0: Vgpr | int, src1: Sgpr | Vgpr | int):
        self.instructions.append(
            [lambda: f"v_add_u32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def v_add_i32(self, dst: Vgpr, src0: Vgpr | int, src1: Sgpr | Vgpr | int):
        self.instructions.append(
            [lambda: f"v_add_i32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def v_lshlrev_b32(
        self, dst: Vgpr, shift: Vgpr | int | float, src: Sgpr | Vgpr | int | float
    ):
        self.instructions.append(
            [
                lambda: f"v_lshlrev_b32 {str(dst)}, {str(shift)}, {str(src)}",
                dst,
                shift,
                src,
            ]
        )

    @count_gprs
    def v_lshrrev_b32(
        self, dst: Vgpr, shift: Vgpr | int | float, src: Sgpr | Vgpr | int | float
    ):
        self.instructions.append(
            [
                lambda: f"v_lshrrev_b32 {str(dst)}, {str(shift)}, {str(src)}",
                dst,
                shift,
                src,
            ]
        )

    @count_gprs
    def v_mul_lo_u32(self, dst: Vgpr, src0: Vgpr | int, src1: Sgpr | Vgpr | int):
        self.instructions.append(
            [
                lambda: f"v_mul_lo_u32 {str(dst)}, {str(src0)}, {str(src1)}",
                dst,
                src0,
                src1,
            ]
        )

    @count_gprs
    def v_mul_f32(self, dst: Vgpr, src0: Vgpr | float, src1: Sgpr | Vgpr | float):
        self.instructions.append(
            [
                lambda: f"v_mul_f32 {str(dst)}, {str(src0)}, {str(src1)}",
                dst,
                src0,
                src1,
            ]
        )

    @count_gprs
    def v_fma_f32(
        self,
        dst: Vgpr,
        src0: Vgpr | float,
        src1: Sgpr | Vgpr | float,
        src2: Sgpr | Vgpr | float,
    ):
        self.instructions.append(
            [
                lambda: f"v_fma_f32 {str(dst)}, {str(src0)}, {str(src1)}, {str(src2)}",
                dst,
                src0,
                src1,
                src2,
            ]
        )

    @count_gprs
    def v_perm_b32(
        self,
        dst: Vgpr,
        src0: Vgpr | int,
        src1: Vgpr | int,
        src2: Sgpr | Vgpr | int,
    ):
        self.instructions.append(
            [
                lambda: f"v_perm_b32 {str(dst)}, {str(src0)}, {str(src1)}, {str(src2)}",
                dst,
                src0,
                src1,
                src2,
            ]
        )

    @count_gprs
    def v_mov_b64(self, dst: VgprRange, src: VgprRange | int | float):
        self.instructions.append(
            [lambda: f"v_mov_b64 {str(dst)}, {str(src)}", dst, src]
        )

    @count_gprs
    def v_accvgpr_write_b32(self, dst: AccVgpr, src: int | Vgpr):
        self.instructions.append(
            [lambda: f"v_accvgpr_write_b32 {str(dst)}, {str(src)}", dst, src]
        )

    @count_gprs
    def v_accvgpr_read_b32(self, dst: Vgpr, src: AccVgpr):
        self.instructions.append(
            [lambda: f"v_accvgpr_read_b32 {str(dst)}, {str(src)}", dst, src]
        )

    @count_gprs
    def v_mfma_f32_16x16x4f32(
        self, acc: AccVgprRange, a: Vgpr, b: Vgpr, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x4f32 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_32x32x2f32(
        self, acc: AccVgprRange, a: Vgpr, b: Vgpr, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x2f32 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_32x32x8f16(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x8f16 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_16x16x16f16(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x16f16 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_wmma_f32_16x16x16_f16(
        self, dst: VgprRange, src0: VgprRange, src1: VgprRange, src2: VgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_wmma_f32_16x16x16_f16 {str(dst)}, {str(src0)}, {str(src1)}, {str(src2)}",
                dst,
                src0,
                src1,
                src2,
            ]
        )

    def mfma_inst(self, mfma: Tuple[int, int, int, int]):
        if mfma == (16, 16, 1, 4):
            return self.v_mfma_f32_16x16x4f32
        elif mfma == (32, 32, 1, 2):
            return self.v_mfma_f32_32x32x2f32
        elif mfma == (32, 32, 1, 8):
            return self.v_mfma_f32_32x32x8f16
        elif mfma == (16, 16, 1, 16):
            return self.v_mfma_f32_16x16x16f16
        assert False, f"Unsupported mfma shape: {mfma}"

    def materialize(self):
        return "\n".join([inst[0]() for inst in self.instructions])


def gpu_function(func):
    def wrapper(context, *args, **kwargs):
        if context is None:
            context = GpuContext()
        return func(context, *args, **kwargs)

    return wrapper


class DataType(IntEnum):
    FP32 = 0
    FP16 = 1
    BF16 = 2
    INT8 = 3


def datatype_size(dtype: DataType):
    if dtype == DataType.FP32:
        return 4
    elif dtype in (DataType.FP16, DataType.BF16):
        return 2
    elif dtype == DataType.INT8:
        return 1

    assert False, "unrecognized type"


class GemmOptimizations:
    def __init__(
        self,
        level: int,
        wgm: int | None = None,
        wgm_xcc: int | None = None,
        plr: int | None = None,
        gw: int | None = None,
        map_k_idx: int | None = None,
        scheduling_policy: Optional[Any] = None,
    ):
        from generator.scheduler import SchedulingPolicy
        self.level = level
        self.wgm = 1
        self.wgm_xcc = wgm_xcc if wgm_xcc is not None else 1
        self.plr = 0
        self.gw = 0
        self.map_k_idx = 0
        self.scheduling_policy = (
            scheduling_policy if scheduling_policy is not None else SchedulingPolicy.ROUNDROBIN
        )
        self._setup_optimizations()
        if wgm is not None:
            self.wgm = wgm
        if plr is not None:
            self.plr = plr
        if gw is not None:
            self.gw = gw
        if map_k_idx is not None:
            self.map_k_idx = map_k_idx

    def _setup_optimizations(self):
        if self.level != 0:
            self.plr = 1
            self.gw = 1


class GemmSolutionConfig:
    def __init__(
        self,
        a_type: DataType,
        b_type: DataType,
        cd_type: DataType,
        scalar_type: DataType,
        mfma: Tuple[int, int, int, int],
        wave_group: Tuple[int, int],
        wave_tiling: Tuple[int, int],
        depth_k: int,
        trans_a: bool,
        trans_b: bool,
        vmem_stage: int = 1,
        single_buffer_lds: bool = False,
        wgm: int = 1,
        wgm_xcc: int = 1,
        barrier_reduction: bool = False,
        disperse_reads: bool = False,
        vector_ds_read: bool = False,
        ds_read_b128: bool = False,
        single_lds_base: bool = False,
        lds_pad_a: Optional[int] = None,
        lds_pad_b: Optional[int] = None,
        lds_block_size_per_pad_b: int = 0,
        direct_to_vgpr_a: bool = False,
        stagger_u: int = 0,
        split_lds_write_b32: bool = False,
        split_lds_write_b64: bool = False,
        split_lds_read_b64: bool = False,
        vwb: int = 1,
        dtva_pgr2: bool = False,
    ):
        self.dtva_pgr2 = dtva_pgr2
        self.split_lds_write_b32 = split_lds_write_b32
        self.split_lds_write_b64 = split_lds_write_b64
        self.split_lds_read_b64 = split_lds_read_b64
        self.vwb = vwb
        self.stagger_u = stagger_u
        self.a_type = a_type
        self.b_type = b_type
        self.cd_type = cd_type
        self.scalar_type = scalar_type
        self.wave_group = wave_group
        self.trans_a = trans_a
        self.trans_b = trans_b
        self.mfma = mfma
        self.wave_tiling = wave_tiling
        self.depth_k = depth_k
        self.vmem_stage = vmem_stage
        self.single_buffer_lds = single_buffer_lds
        self.wgm = wgm
        self.wgm_xcc = wgm_xcc
        self.barrier_reduction = barrier_reduction
        self.disperse_reads = disperse_reads
        self.single_lds_base = single_lds_base or ds_read_b128 or direct_to_vgpr_a
        self.ds_read_b128 = ds_read_b128
        self.vector_ds_read = True if ds_read_b128 else vector_ds_read
        self.user_lds_pad_a = lds_pad_a
        self.user_lds_pad_b = lds_pad_b
        self.lds_block_size_per_pad_b = lds_block_size_per_pad_b
        self.direct_to_vgpr_a = direct_to_vgpr_a
        self.wavefront_size = 64
        self.name = None

        if self.lds_usage_bytes >= MAX_LDS_NUM_BYTES:
            raise RuntimeError(
                f"LDS usage exceeds {MAX_LDS_NUM_BYTES}: {self.lds_usage_bytes}"
            )

        if not all(
            (wave_group[i] & (wave_group[i] - 1)) == 0 for i in range(len(wave_group))
        ):
            raise RuntimeError(
                f"Invalid wave group: {wave_group}"
            )

        num_reg_per_thread = self.mfma[0] * self.mfma[1] // self.wavefront_size
        total_agpr = self.wave_tiling[0] * self.wave_tiling[1] * num_reg_per_thread
        if total_agpr > 256:
            raise RuntimeError(
                f"AGPR usage exceeds 256: {total_agpr} (wave_tiling={self.wave_tiling}, mfma={self.mfma})"
            )

    @property
    def tile_size(self) -> Tuple[int, int]:
        return (
            self.mfma[0] * self.wave_group[0] * self.wave_tiling[0],
            self.mfma[1] * self.wave_group[1] * self.wave_tiling[1],
        )

    @property
    def num_workitems(self):
        return self.wave_group[0] * self.wave_group[1] * self.wavefront_size

    @property
    def num_bytes_per_buffer_load(self) -> Tuple[int, int]:
        t0, t1 = self.tile_size

        def num_bytes_loads(t, k, dtype):
            num_bytes = t * k * datatype_size(dtype)
            assert num_bytes % self.num_workitems == 0
            return num_bytes // self.num_workitems

        num_bytes_load_a = num_bytes_loads(t0, self.depth_k, self.a_type)
        num_bytes_load_b = num_bytes_loads(t1, self.depth_k, self.b_type)
        def get_vec_width(num_bytes_load):
            for v in [16, 8, 4]:
                if num_bytes_load >= v and num_bytes_load % v == 0:
                    return v
            raise RuntimeError(
                f"Buffer load bytes {num_bytes_load} not divisible by 4, 8, or 16"
            )

        vec_a = get_vec_width(num_bytes_load_a)
        vec_b = get_vec_width(num_bytes_load_b)
        return vec_a, vec_b

    @property
    def num_dwords_per_buffer_load(self) -> Tuple[int, int]:
        NUM_BYTES_DWORD = 4
        b0, b1 = self.num_bytes_per_buffer_load
        b0 //= NUM_BYTES_DWORD
        b1 //= NUM_BYTES_DWORD
        if any((i & (i - 1)) for i in (b0, b1)):
            raise RuntimeError("Invalid buffer load")
        return b0, b1

    @property
    def num_elements_per_ds_read(self) -> Tuple[int, int]:
        if self.a_type == DataType.FP16 and self.mfma[3] >= 8:
            return 4, 4
        return 1, 1

    @property
    def num_bytes_per_ds_read(self) -> Tuple[int, int]:
        if self.vector_ds_read:
            return 16, 16
        return (
            self.num_elements_per_ds_read[0] * datatype_size(self.a_type),
            self.num_elements_per_ds_read[1] * datatype_size(self.b_type),
        )

    @property
    def lds_offset_bytes(self) -> Tuple[int, int]:
        if getattr(self, "direct_to_vgpr_a", False):
            return 0, 0
        stride_elem_a = (
            self.depth_k + self.lds_pad_bytes[0] // datatype_size(self.a_type)
            if self.trans_a
            else self.tile_size[0] + self.lds_pad_bytes[0] // datatype_size(self.a_type)
        )
        dim1_a = self.tile_size[0] if self.trans_a else self.depth_k
        return 0, stride_elem_a * dim1_a * datatype_size(self.a_type)

    @property
    def lds_pad_b(self) -> int:
        return self.user_lds_pad_b if getattr(self, "user_lds_pad_b", None) is not None else self._auto_lds_pad_b()

    @property
    def lds_swap_offset_bytes(self) -> int:
        if getattr(self, "direct_to_vgpr_a", False):
            if getattr(self, "lds_block_size_per_pad_b", 0) > 0 and self.lds_pad_b > 0:
                unpadded_size = (self.tile_size[1] if self.trans_b else self.depth_k) * (self.depth_k if self.trans_b else self.tile_size[1]) * datatype_size(self.b_type)
                pad_bytes = self.lds_pad_b * datatype_size(self.b_type)
                return unpadded_size + (unpadded_size // self.lds_block_size_per_pad_b) * pad_bytes
            stride_elem_b = (
                self.tile_size[1] + self.lds_pad_bytes[1] // datatype_size(self.b_type)
                if self.trans_b
                else self.depth_k + self.lds_pad_bytes[1] // datatype_size(self.b_type)
            )
            dim1_b = self.depth_k if self.trans_b else self.tile_size[1]
            return stride_elem_b * dim1_b * datatype_size(self.b_type)

        stride_elem_a = (
            self.depth_k + self.lds_pad_bytes[0] // datatype_size(self.a_type)
            if self.trans_a
            else self.tile_size[0] + self.lds_pad_bytes[0] // datatype_size(self.a_type)
        )
        dim1_a = self.tile_size[0] if self.trans_a else self.depth_k
        size_a = stride_elem_a * dim1_a * datatype_size(self.a_type)

        stride_elem_b = (
            self.tile_size[1] + self.lds_pad_bytes[1] // datatype_size(self.b_type)
            if self.trans_b
            else self.depth_k + self.lds_pad_bytes[1] // datatype_size(self.b_type)
        )
        dim1_b = self.depth_k if self.trans_b else self.tile_size[1]
        size_b = stride_elem_b * dim1_b * datatype_size(self.b_type)

        return size_a + size_b

    @property
    def lds_partitions(self) -> int:
        if self.single_buffer_lds:
            return 1
        return 2 if getattr(self, "direct_to_vgpr_a", False) else (self.vmem_stage + 1)

    @property
    def lds_usage_bytes(self) -> int:
        return self.lds_partitions * self.lds_swap_offset_bytes

    @property
    def lds_pad_bytes(self) -> Tuple[int, int]:
        pad_a = self.user_lds_pad_a if getattr(self, "user_lds_pad_a", None) is not None else self._auto_lds_pad_a()
        pad_b = self.user_lds_pad_b if getattr(self, "user_lds_pad_b", None) is not None else self._auto_lds_pad_b()
        return (
            pad_a * datatype_size(self.a_type),
            pad_b * datatype_size(self.b_type),
        )

    def _auto_lds_pad_a(self) -> int:
        if getattr(self, "direct_to_vgpr_a", False):
            return 0
        best_pad = 0
        min_conflict = 999
        elem_size = datatype_size(self.a_type)
        # Enforce 16-byte alignment (8 elements for FP16, 4 elements for FP32)
        align_elems = max(4, 16 // elem_size)
        candidate_pads = [i * align_elems for i in range(12)]

        is_b128 = getattr(self, "ds_read_b128", False)
        vec_ds = getattr(self, "vector_ds_read", False) or is_b128
        if vec_ds:
            bytes_per_thread = 16
            threads_per_beat = max(1, 128 // bytes_per_thread)
            num_beats = max(1, self.wavefront_size // threads_per_beat)
        else:
            bytes_per_thread = self.num_bytes_per_ds_read[0]
            threads_per_beat = max(1, 128 // bytes_per_thread)
            num_beats = max(1, self.wavefront_size // threads_per_beat)

        for pad in candidate_pads:
            if not self.trans_a:
                stride = self.tile_size[0] + pad
            else:
                stride = self.depth_k + pad

            if vec_ds and not is_b128:
                step_k_bytes = (
                    self.mfma[3] * elem_size
                    if self.trans_a
                    else self.mfma[3] * stride * elem_size
                )

            max_conf_across_beats = 0
            for b in range(num_beats):
                bank_counts = {}
                for wt in range(b * threads_per_beat, (b + 1) * threads_per_beat):
                    t_row = wt & (self.mfma[0] - 1)
                    t_col = (wt // self.mfma[0]) * (self.num_elements_per_ds_read[0] if not vec_ds else 4)
                    if is_b128:
                        if not self.trans_a:
                            base_addr = (t_col * stride + t_row * 2) * elem_size
                        else:
                            base_addr = (t_row * stride + t_col * 2) * elem_size
                        addrs = [base_addr]
                        banks_per_addr = 4
                    elif vec_ds:
                        if not self.trans_a:
                            base_addr = (t_col * stride + t_row) * elem_size
                        else:
                            base_addr = (t_row * stride + t_col) * elem_size
                        addrs = [base_addr, base_addr + step_k_bytes]
                        banks_per_addr = 2
                    else:
                        if not self.trans_a:
                            base_addr = (t_col * stride + t_row) * elem_size
                        else:
                            base_addr = (t_row * stride + t_col) * elem_size
                        addrs = [base_addr]
                        banks_per_addr = 2 if bytes_per_thread == 8 else 1

                    for a in addrs:
                        for b_off in range(banks_per_addr):
                            bank = ((a + b_off * 4) // 4) % 32
                            bank_counts[bank] = bank_counts.get(bank, 0) + 1
                conf = max(bank_counts.values()) if bank_counts else 0
                if conf > max_conf_across_beats:
                    max_conf_across_beats = conf

            if max_conf_across_beats < min_conflict:
                min_conflict = max_conf_across_beats
                best_pad = pad
            elif max_conf_across_beats == min_conflict and pad < best_pad:
                best_pad = pad
        return best_pad

    @property
    def num_unrolled_iters(self) -> int:
        return self.depth_k // self.mfma[3]

    @property
    def canonical_name(self) -> str:
        type_prefixes = {
            DataType.FP32: "s",
            DataType.FP16: "h",
            DataType.BF16: "b",
            DataType.INT8: "i8",
        }
        p = type_prefixes.get(self.a_type, "custom")
        gemm_type = f"{p}gemm"

        ta = "t" if self.trans_a else "n"
        tb = "t" if self.trans_b else "n"
        layout_str = f"{ta}{tb}"

        mt0 = self.tile_size[0]
        mt1 = self.tile_size[1]
        k = self.depth_k
        tile_str = f"b{mt0}x{mt1}x{k}"

        wg_str = f"wg{self.wave_group[0]}x{self.wave_group[1]}"
        wt_str = f"wt{self.wave_tiling[0]}x{self.wave_tiling[1]}"
        mfma_str = f"mfma{self.mfma[0]}x{self.mfma[1]}x{self.mfma[3]}"
        buf_str = "sgl" if self.single_buffer_lds else "dbl"
        vs_str = f"vs{self.vmem_stage + 1}"
        wgm_str = f"_wgm{self.wgm}" if self.wgm > 1 else ""
        wgmxcc_str = f"_wgmxcc{self.wgm_xcc}" if getattr(self, "wgm_xcc", 1) > 1 else ""
        dtva_str = "_dtva" if getattr(self, "direct_to_vgpr_a", False) else ""
        su_str = f"_su{self.stagger_u}" if getattr(self, "stagger_u", 0) > 0 else ""

        return f"{gemm_type}_{layout_str}_{tile_str}_{wg_str}_{wt_str}_{mfma_str}_{buf_str}_{vs_str}{wgm_str}{wgmxcc_str}{dtva_str}{su_str}"

    def to_dict(self) -> Dict:
        return {
            "a_type": int(self.a_type),
            "b_type": int(self.b_type),
            "cd_type": int(self.cd_type),
            "scalar_type": int(self.scalar_type),
            "wave_group": self.wave_group,
            "trans_a": self.trans_a,
            "trans_b": self.trans_b,
            "mfma": self.mfma,
            "wave_tiling": self.wave_tiling,
            "depth_k": self.depth_k,
            "vmem_stage": self.vmem_stage,
            "single_buffer_lds": self.single_buffer_lds,
            "wgm": int(self.wgm),
            "wgm_xcc": int(getattr(self, "wgm_xcc", 1)),
            "barrier_reduction": self.barrier_reduction,
            "disperse_reads": self.disperse_reads,
            "vector_ds_read": self.vector_ds_read,
            "ds_read_b128": getattr(self, "ds_read_b128", False),
            "single_lds_base": getattr(self, "single_lds_base", False),
            "direct_to_vgpr_a": getattr(self, "direct_to_vgpr_a", False),
            "dtva_pgr2": getattr(self, "dtva_pgr2", False),
            "split_lds_write_b32": getattr(self, "split_lds_write_b32", False),
            "split_lds_write_b64": getattr(self, "split_lds_write_b64", False),
            "split_lds_read_b64": getattr(self, "split_lds_read_b64", False),
            "vwb": getattr(self, "vwb", 1),
            "stagger_u": getattr(self, "stagger_u", 0),
            "lds_block_size_per_pad_b": getattr(self, "lds_block_size_per_pad_b", 0),
            "wavefront_size": self.wavefront_size,
            "lds_usage_bytes": self.lds_usage_bytes,
            "name": self.name if self.name else "",
        }

    def from_dict(self, d):
        self.a_type = DataType(d["a_type"])
        self.b_type = DataType(d["b_type"])
        self.cd_type = DataType(d["cd_type"])
        self.scalar_type = DataType(d["scalar_type"])
        self.wave_group = d["wave_group"]
        self.trans_a = d["trans_a"]
        self.trans_b = d["trans_b"]
        self.mfma = d["mfma"]
        self.wave_tiling = d["wave_tiling"]
        self.depth_k = d["depth_k"]
        self.vmem_stage = d.get("vmem_stage", 1)
        self.stagger_u = d.get("stagger_u", 0)
        self.single_buffer_lds = d.get("single_buffer_lds", False)
        self.wgm = d.get("wgm", 1)
        self.wgm_xcc = d.get("wgm_xcc", 1)
        self.barrier_reduction = d.get("barrier_reduction", False)
        self.disperse_reads = d.get("disperse_reads", False)
        self.single_lds_base = d.get("single_lds_base", False)
        self.ds_read_b128 = d.get("ds_read_b128", False)
        self.vector_ds_read = d.get("vector_ds_read", False) or self.ds_read_b128
        self.single_lds_base = self.single_lds_base or self.ds_read_b128
        self.direct_to_vgpr_a = d.get("direct_to_vgpr_a", False)
        self.lds_block_size_per_pad_b = d.get("lds_block_size_per_pad_b", 0)
        self.dtva_pgr2 = d.get("dtva_pgr2", False)
        self.split_lds_write_b32 = d.get("split_lds_write_b32", False)
        self.split_lds_write_b64 = d.get("split_lds_write_b64", False)
        self.split_lds_read_b64 = d.get("split_lds_read_b64", False)
        self.vwb = d.get("vwb", 1)
        self.wavefront_size = d["wavefront_size"]
        self.lds_usage_bytes = d["lds_usage_bytes"]
        self.name = d["name"]

    def _auto_lds_pad_b(self) -> int:
        best_pad = 0
        min_conflict = 999
        elem_size = datatype_size(self.b_type)
        # Enforce 16-byte alignment (8 elements for FP16, 4 elements for FP32)
        align_elems = max(4, 16 // elem_size)
        candidate_pads = [i * align_elems for i in range(12)]

        is_b128 = getattr(self, "ds_read_b128", False)
        vec_ds = getattr(self, "vector_ds_read", False) or is_b128
        if vec_ds:
            bytes_per_thread = 16
            threads_per_beat = max(1, 128 // bytes_per_thread)
            num_beats = max(1, self.wavefront_size // threads_per_beat)
        else:
            bytes_per_thread = self.num_bytes_per_ds_read[1]
            threads_per_beat = max(1, 128 // bytes_per_thread)
            num_beats = max(1, self.wavefront_size // threads_per_beat)

        for pad in candidate_pads:
            if not self.trans_b:
                stride = self.depth_k + pad
            else:
                stride = self.tile_size[1] + pad

            if vec_ds and not is_b128:
                step_k_bytes = (
                    self.mfma[3] * elem_size
                    if not self.trans_b
                    else self.mfma[3] * stride * elem_size
                )

            max_conf_across_beats = 0
            for b in range(num_beats):
                bank_counts = {}
                for wt in range(b * threads_per_beat, (b + 1) * threads_per_beat):
                    t_col = wt & (self.mfma[1] - 1)
                    t_row = (wt // self.mfma[1]) * (self.num_elements_per_ds_read[1] if not vec_ds else 4)
                    if is_b128:
                        if not self.trans_b:
                            base_addr = (t_col * stride + t_row * 2) * elem_size
                        else:
                            base_addr = (t_row * stride + t_col * 2) * elem_size
                        addrs = [base_addr]
                        banks_per_addr = 4
                    elif vec_ds:
                        if not self.trans_b:
                            base_addr = (t_col * stride + t_row) * elem_size
                        else:
                            base_addr = (t_row * stride + t_col) * elem_size
                        addrs = [base_addr, base_addr + step_k_bytes]
                        banks_per_addr = 2
                    else:
                        if not self.trans_b:
                            base_addr = (t_col * stride + t_row) * elem_size
                        else:
                            base_addr = (t_row * stride + t_col) * elem_size
                        addrs = [base_addr]
                        banks_per_addr = 2 if bytes_per_thread == 8 else 1

                    for a in addrs:
                        for b_off in range(banks_per_addr):
                            bank = ((a + b_off * 4) // 4) % 32
                            bank_counts[bank] = bank_counts.get(bank, 0) + 1
                conf = max(bank_counts.values()) if bank_counts else 0
                if conf > max_conf_across_beats:
                    max_conf_across_beats = conf

            if max_conf_across_beats < min_conflict:
                min_conflict = max_conf_across_beats
                best_pad = pad
            elif max_conf_across_beats == min_conflict and pad < best_pad:
                best_pad = pad
        return best_pad


def get_magic_u32(d: int) -> int:
    m = (1 << 32) // d + 1
    if all(((n * m) >> 32) == n // d for n in range(65536)):
        return m
    raise ValueError(f"Could not find magic multiplier for divisor {d}")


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
                    context.v_and_b32(v_k_base, 48, Vgpr(vgprs.t_col))              # wt_id & 48
                    context.v_lshrrev_b32(v_k_base, 1, v_k_base)                    # k_base = (wt_id // 16) * 8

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
                            context.v_lshlrev_b32(dst_reg, 1, dst_reg)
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
                8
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
            8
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
                    context.mfma_inst(config.mfma)(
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
            return lambda: context.mfma_inst(config.mfma)(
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
            lat = 16 if (config.mfma[0] == 16 or config.a_type == DataType.FP16) else 32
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

        def gw_naive():
            for j, col in enumerate(vgprs.gl_offset_d):
                for i, row in enumerate(col):
                    context.comment(f"gw_addr_{i}_{j}")
                    with alloc_tmp_sgpr(1) as stmp:
                        vwb = getattr(config, "vwb", 1)
                        context.v_and_b32(
                            Vgpr(vgprs.t_col), config.mfma[1] - 1, Vgpr(vgprs.wt_id)
                        )
                        if vwb > 1:
                            context.v_lshlrev_b32(
                                Vgpr(vgprs.t_col), int(math.log2(vwb)), Vgpr(vgprs.t_col)
                            )
                            col_base = (j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)
                            context.s_mov_b32(stmp, col_base)
                        else:
                            context.s_mov_b32(stmp, j * config.wave_group[1] * config.mfma[1])
                        context.v_add_u32(Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), stmp)
                        context.v_add_i32(
                            Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), Vgpr(vgprs.w_col)
                        )
                        if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                            W = config.wave_tiling[0]
                            context.v_lshrrev_b32(
                                Vgpr(vgprs.t_row),
                                int(math.log2(config.mfma[1])),
                                Vgpr(vgprs.wt_id),
                            )
                            context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4 * W, Vgpr(vgprs.t_row))
                            context.s_mov_b32(stmp, i)
                            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                            vtmp = Vgpr(vgprs.valu_c[0][0])
                            context.v_mul_lo_u32(vtmp, W, Vgpr(vgprs.w_row))
                            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
                        elif getattr(config, "direct_to_vgpr_a", False):
                            context.v_lshrrev_b32(
                                Vgpr(vgprs.t_row),
                                int(math.log2(config.mfma[1])),
                                Vgpr(vgprs.wt_id),
                            )
                            context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
                            context.s_mov_b32(stmp, i * config.mfma[0])
                            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                            vtmp = Vgpr(vgprs.valu_c[0][0])
                            context.v_mul_lo_u32(vtmp, config.wave_tiling[0], Vgpr(vgprs.w_row))
                            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
                        else:
                            context.v_lshrrev_b32(
                                Vgpr(vgprs.t_row),
                                int(math.log2(config.mfma[1])),
                                Vgpr(vgprs.wt_id),
                            )
                            context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
                            context.s_mov_b32(stmp, i * config.wave_group[0] * config.mfma[0])
                            context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), stmp)
                            context.v_add_i32(
                                Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.w_row)
                            )
                        context.comment(f"setup voffset_c_{i}_{j}")
                        context.v_mul_lo_u32(
                            Vgpr(vgprs.gl_offset_c[j][i]),
                            Vgpr(vgprs.t_col),
                            Sgpr(sgprs.stride_c_1),
                        )
                        context.v_add_u32(
                            Vgpr(vgprs.gl_offset_c[j][i]),
                            Vgpr(vgprs.gl_offset_c[j][i]),
                            Vgpr(vgprs.t_row),
                        )
                        context.v_mul_lo_u32(
                            Vgpr(vgprs.gl_offset_c[j][i]),
                            Vgpr(vgprs.gl_offset_c[j][i]),
                            datatype_size(config.cd_type),
                        )
                        context.comment(f"setup voffset_d_{i}_{j}")
                        context.v_mul_lo_u32(
                            Vgpr(vgprs.gl_offset_d[j][i]),
                            Vgpr(vgprs.t_col),
                            Sgpr(sgprs.stride_d_1),
                        )
                        context.v_add_u32(
                            Vgpr(vgprs.gl_offset_d[j][i]),
                            Vgpr(vgprs.gl_offset_d[j][i]),
                            Vgpr(vgprs.t_row),
                        )
                        context.v_mul_lo_u32(
                            Vgpr(vgprs.gl_offset_d[j][i]),
                            Vgpr(vgprs.gl_offset_d[j][i]),
                            datatype_size(config.cd_type),
                        )

            context.label(lbl("gw"))
            with alloc_tmp_sgpr(1) as stmp:
                context.s_and_b32(stmp, Sgpr(sgprs.beta), 0x7FFFFFFF)
                context.s_cmp_eq_u32(stmp, 0)
                context.s_cbranch_scc1(lbl("gw_naive_beta_zero"))

            # Path for beta != 0
            for j, col in enumerate(agprs.arpgs):
                for i, row in enumerate(col):
                    context.comment(f"gw_{i}_{j}")
                    skip_lbl = lbl(f"skip_gw_{i}_{j}")
                    needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
                    needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
                    needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                    if needs_boundary_check_m:
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                            context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                            context.s_cbranch_scc1(skip_lbl)
                    if needs_boundary_check_n:
                        with alloc_tmp_sgpr(1) as stmp:
                            vwb = getattr(config, "vwb", 1)
                            col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                            context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                            context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                            context.s_cbranch_scc1(skip_lbl)

                    for r in range(agprs.num_reg_per_thread):
                        context.v_accvgpr_read_b32(
                            Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(row + r)
                        )
                    
                    for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                        context.buffer_load_inst(agprs.num_reg_contiguous)(
                            VgprRange(vgprs.valu_c[j][i]+l, agprs.num_reg_contiguous),
                            Vgpr(vgprs.gl_offset_c[j][i]),
                            SgprRange(sgprs.srd_c, 4),
                            Sgpr(gl_offset_c),
                            0,
                        )

                        if agprs.num_reg_per_thread // agprs.num_reg_contiguous > 1:
                            with alloc_tmp_sgpr(1) as stmp:
                                if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                                    increments = config.wave_tiling[0]
                                else:
                                    increments = config.wavefront_size//config.mfma[1]*agprs.num_reg_contiguous
                                context.s_mul_i32(stmp, Sgpr(sgprs.stride_c_0), increments)
                                context.s_mul_i32(stmp, stmp, datatype_size(config.cd_type))
                                context.v_add_u32(Vgpr(vgprs.gl_offset_c[j][i]), Vgpr(vgprs.gl_offset_c[j][i]), stmp)
                    for r in range(agprs.num_reg_per_thread):
                        context.v_mul_f32(
                            Vgpr(vgprs.valu_acc[j][i] + r),
                            Vgpr(vgprs.valu_acc[j][i] + r),
                            Sgpr(sgprs.alpha),
                        )
                    context.s_waitcnt(vmcnt=0)
                    for r in range(agprs.num_reg_per_thread):
                        context.v_fma_f32(
                            Vgpr(vgprs.valu_acc[j][i] + r),
                            Sgpr(sgprs.beta),
                            Vgpr(vgprs.valu_c[j][i] + r),
                            Vgpr(vgprs.valu_acc[j][i] + r),
                        )

                    use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4
                    for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                        context.buffer_store_inst(agprs.num_reg_contiguous, nt=use_nt)(
                            VgprRange(vgprs.valu_acc[j][i]+l, agprs.num_reg_contiguous),
                            Vgpr(vgprs.gl_offset_d[j][i]),
                            SgprRange(sgprs.srd_d, 4),
                            Sgpr(gw_offset_d),
                            0,
                        )

                        if agprs.num_reg_per_thread // agprs.num_reg_contiguous > 1:
                            with alloc_tmp_sgpr(1) as stmp:
                                if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                                    increments = config.wave_tiling[0]
                                else:
                                    increments = config.wavefront_size//config.mfma[1]*agprs.num_reg_contiguous
                                context.s_mul_i32(stmp, Sgpr(sgprs.stride_d_0), increments)
                                context.s_mul_i32(stmp, stmp, datatype_size(config.cd_type))
                                context.v_add_u32(Vgpr(vgprs.gl_offset_d[j][i]), Vgpr(vgprs.gl_offset_d[j][i]), stmp)

                    if needs_boundary_check:
                        context.label(skip_lbl)

            context.s_branch(lbl("gw_naive_end"))

            # Path for beta == 0 (Fast streaming store path)
            context.label(lbl("gw_naive_beta_zero"))
            for j, col in enumerate(agprs.arpgs):
                for i, row in enumerate(col):
                    context.comment(f"gw_naive_zero_{i}_{j}")
                    skip_lbl = lbl(f"skip_gw_naive_zero_{i}_{j}")
                    needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
                    needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
                    needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                    if needs_boundary_check_m:
                        with alloc_tmp_sgpr(1) as stmp:
                            context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                            context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                            context.s_cbranch_scc1(skip_lbl)
                    if needs_boundary_check_n:
                        with alloc_tmp_sgpr(1) as stmp:
                            vwb = getattr(config, "vwb", 1)
                            col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                            context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                            context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                            context.s_cbranch_scc1(skip_lbl)

                    for r in range(agprs.num_reg_per_thread):
                        context.v_accvgpr_read_b32(
                            Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(row + r)
                        )

                    for r in range(agprs.num_reg_per_thread):
                        context.v_mul_f32(
                            Vgpr(vgprs.valu_acc[j][i] + r),
                            Vgpr(vgprs.valu_acc[j][i] + r),
                            Sgpr(sgprs.alpha),
                        )

                    use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4
                    for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                        context.buffer_store_inst(agprs.num_reg_contiguous, nt=use_nt)(
                            VgprRange(vgprs.valu_acc[j][i]+l, agprs.num_reg_contiguous),
                            Vgpr(vgprs.gl_offset_d[j][i]),
                            SgprRange(sgprs.srd_d, 4),
                            Sgpr(gw_offset_d),
                            0,
                        )

                        if agprs.num_reg_per_thread // agprs.num_reg_contiguous > 1:
                            with alloc_tmp_sgpr(1) as stmp:
                                if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                                    increments = config.wave_tiling[0]
                                else:
                                    increments = config.wavefront_size//config.mfma[1]*agprs.num_reg_contiguous
                                context.s_mul_i32(stmp, Sgpr(sgprs.stride_d_0), increments)
                                context.s_mul_i32(stmp, stmp, datatype_size(config.cd_type))
                                context.v_add_u32(Vgpr(vgprs.gl_offset_d[j][i]), Vgpr(vgprs.gl_offset_d[j][i]), stmp)

                    if needs_boundary_check:
                        context.label(skip_lbl)

            context.label(lbl("gw_naive_end"))
            context.s_waitcnt(vmcnt=0)

        def gw_vgpr_minimized():
            vwb = getattr(config, "vwb", 1)
            # 1. Compute base t_col and base t_row at (i=0, j=0)
            context.v_and_b32(
                Vgpr(vgprs.t_col), config.mfma[1] - 1, Vgpr(vgprs.wt_id)
            )
            if vwb > 1:
                context.v_lshlrev_b32(
                    Vgpr(vgprs.t_col), int(math.log2(vwb)), Vgpr(vgprs.t_col)
                )
            context.v_add_i32(
                Vgpr(vgprs.t_col), Vgpr(vgprs.t_col), Vgpr(vgprs.w_col)
            )

            context.v_lshrrev_b32(
                Vgpr(vgprs.t_row),
                int(math.log2(config.mfma[1])),
                Vgpr(vgprs.wt_id),
            )
            if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                W = config.wave_tiling[0]
                context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4 * W, Vgpr(vgprs.t_row))
                vtmp = Vgpr(vgprs.valu_c[0][0])
                context.v_mul_lo_u32(vtmp, W, Vgpr(vgprs.w_row))
                context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
            elif getattr(config, "direct_to_vgpr_a", False):
                context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
                vtmp = Vgpr(vgprs.valu_c[0][0])
                context.v_mul_lo_u32(vtmp, config.wave_tiling[0], Vgpr(vgprs.w_row))
                context.v_add_u32(Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), vtmp)
            else:
                context.v_mul_lo_u32(Vgpr(vgprs.t_row), 4, Vgpr(vgprs.t_row))
                context.v_add_i32(
                    Vgpr(vgprs.t_row), Vgpr(vgprs.t_row), Vgpr(vgprs.w_row)
                )

            # 2. Compute base voffset for D
            base_voffset_d = vgprs.gl_offset_d[0][0]
            context.v_mul_lo_u32(
                Vgpr(base_voffset_d),
                Vgpr(vgprs.t_col),
                Sgpr(sgprs.stride_d_1),
            )
            context.v_add_u32(
                Vgpr(base_voffset_d),
                Vgpr(base_voffset_d),
                Vgpr(vgprs.t_row),
            )
            context.v_mul_lo_u32(
                Vgpr(base_voffset_d),
                Vgpr(base_voffset_d),
                datatype_size(config.cd_type),
            )

            # Row step (in bytes) between consecutive row tiles i:
            if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                row_elem_step = 1
            elif getattr(config, "direct_to_vgpr_a", False):
                row_elem_step = config.mfma[0]
            else:
                row_elem_step = config.wave_group[0] * config.mfma[0]
            row_step_bytes = row_elem_step * datatype_size(config.cd_type)

            # Intra-tile chunk step (in bytes) if num_reg_per_thread > num_reg_contiguous:
            if getattr(config, "direct_to_vgpr_a", False) and not config.trans_a:
                chunk_increments = config.wave_tiling[0]
            else:
                chunk_increments = (config.wavefront_size // config.mfma[1]) * agprs.num_reg_contiguous
            chunk_step_bytes = chunk_increments * datatype_size(config.cd_type)

            col_step_elem = config.wave_group[1] * config.mfma[1]

            # 3. Check beta == 0
            with alloc_tmp_sgpr(1) as stmp:
                context.s_and_b32(stmp, Sgpr(sgprs.beta), 0x7FFFFFFF)
                context.s_cmp_eq_u32(stmp, 0)
                context.s_cbranch_scc1(lbl("gw_min_beta_zero"))

            # ----------------------------------------------------
            # Path for beta != 0
            # ----------------------------------------------------
            base_voffset_c = vgprs.gl_offset_c[0][0]
            context.v_mul_lo_u32(
                Vgpr(base_voffset_c),
                Vgpr(vgprs.t_col),
                Sgpr(sgprs.stride_c_1),
            )
            context.v_add_u32(
                Vgpr(base_voffset_c),
                Vgpr(base_voffset_c),
                Vgpr(vgprs.t_row),
            )
            context.v_mul_lo_u32(
                Vgpr(base_voffset_c),
                Vgpr(base_voffset_c),
                datatype_size(config.cd_type),
            )

            with alloc_tmp_sgpr(4 if vwb > 1 else 2) as srange_cols:
                if vwb > 1:
                    stmp_col_d, stmp_col_c, stmp_col_d_jump, stmp_col_c_jump = srange_cols.split()
                    jump_elem = vwb * col_step_elem - (vwb - 1)
                    context.s_mul_i32(stmp_col_d, Sgpr(sgprs.stride_d_1), datatype_size(config.cd_type))
                    context.s_mul_i32(stmp_col_c, Sgpr(sgprs.stride_c_1), datatype_size(config.cd_type))
                    context.s_mul_i32(stmp_col_d_jump, Sgpr(sgprs.stride_d_1), jump_elem * datatype_size(config.cd_type))
                    context.s_mul_i32(stmp_col_c_jump, Sgpr(sgprs.stride_c_1), jump_elem * datatype_size(config.cd_type))
                else:
                    stmp_col_d, stmp_col_c = srange_cols.split()
                    context.s_mul_i32(
                        stmp_col_d,
                        Sgpr(sgprs.stride_d_1),
                        col_step_elem * datatype_size(config.cd_type),
                    )
                    context.s_mul_i32(
                        stmp_col_c,
                        Sgpr(sgprs.stride_c_1),
                        col_step_elem * datatype_size(config.cd_type),
                    )

                for j in range(len(vgprs.gl_offset_d)):
                    for i in range(len(vgprs.gl_offset_d[j])):
                        skip_lbl = lbl(f"skip_gw_min_{i}_{j}")
                        needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
                        needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
                        needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                        if needs_boundary_check_m:
                            with alloc_tmp_sgpr(1) as stmp:
                                context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                                context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                                context.s_cbranch_scc1(skip_lbl)
                        if needs_boundary_check_n:
                            with alloc_tmp_sgpr(1) as stmp:
                                col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                                context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                                context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                                context.s_cbranch_scc1(skip_lbl)

                        for r in range(agprs.num_reg_per_thread):
                            context.v_accvgpr_read_b32(
                                Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(agprs.arpgs[j][i] + r)
                            )

                        for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                            c_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                            context.buffer_load_inst(agprs.num_reg_contiguous)(
                                VgprRange(vgprs.valu_c[j][i] + l, agprs.num_reg_contiguous),
                                Vgpr(base_voffset_c),
                                SgprRange(sgprs.srd_c, 4),
                                Sgpr(gl_offset_c),
                                c_offset,
                            )

                        for r in range(agprs.num_reg_per_thread):
                            context.v_mul_f32(
                                Vgpr(vgprs.valu_acc[j][i] + r),
                                Vgpr(vgprs.valu_acc[j][i] + r),
                                Sgpr(sgprs.alpha),
                            )
                        context.s_waitcnt(vmcnt=0)
                        for r in range(agprs.num_reg_per_thread):
                            context.v_fma_f32(
                                Vgpr(vgprs.valu_acc[j][i] + r),
                                Sgpr(sgprs.beta),
                                Vgpr(vgprs.valu_c[j][i] + r),
                                Vgpr(vgprs.valu_acc[j][i] + r),
                            )

                        use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4
                        for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                            d_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                            context.buffer_store_inst(agprs.num_reg_contiguous, nt=use_nt)(
                                VgprRange(vgprs.valu_acc[j][i] + l, agprs.num_reg_contiguous),
                                Vgpr(base_voffset_d),
                                SgprRange(sgprs.srd_d, 4),
                                Sgpr(gw_offset_d),
                                d_offset,
                            )

                        if needs_boundary_check:
                            context.label(skip_lbl)

                    if j < len(vgprs.gl_offset_d) - 1:
                        if vwb > 1 and (j + 1) % vwb == 0:
                            context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d_jump)
                            context.s_add_i32(Sgpr(gl_offset_c), Sgpr(gl_offset_c), stmp_col_c_jump)
                        else:
                            context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d)
                            context.s_add_i32(Sgpr(gl_offset_c), Sgpr(gl_offset_c), stmp_col_c)

            context.s_branch(lbl("gw_min_end"))

            # ----------------------------------------------------
            # Path for beta == 0 (Fast streaming store path)
            # ----------------------------------------------------
            context.label(lbl("gw_min_beta_zero"))
            with alloc_tmp_sgpr(2 if vwb > 1 else 1) as srange_cols_zero:
                if vwb > 1:
                    stmp_col_d, stmp_col_d_jump = srange_cols_zero.split()
                    jump_elem = vwb * col_step_elem - (vwb - 1)
                    context.s_mul_i32(stmp_col_d, Sgpr(sgprs.stride_d_1), datatype_size(config.cd_type))
                    context.s_mul_i32(stmp_col_d_jump, Sgpr(sgprs.stride_d_1), jump_elem * datatype_size(config.cd_type))
                else:
                    stmp_col_d = srange_cols_zero
                    context.s_mul_i32(
                        stmp_col_d,
                        Sgpr(sgprs.stride_d_1),
                        col_step_elem * datatype_size(config.cd_type),
                    )

                wt0 = len(vgprs.gl_offset_d[0])
                epilogue_pool_base = (vgprs.valu_acc[0][0] + agprs.num_reg_per_thread + 3) // 4 * 4
                avail_epilogue_bufs = max(0, (context.max_vgpr - epilogue_pool_base) // agprs.num_reg_per_thread)
                needs_boundary_check_m = (config.tile_size[0] & (config.tile_size[0] - 1)) != 0
                needs_boundary_check_n = (config.tile_size[1] & (config.tile_size[1] - 1)) != 0
                use_pipelined_epilogue = (not needs_boundary_check_m) and (avail_epilogue_bufs >= 2 * wt0)
                use_nt = any(a in arch for a in ["gfx940", "gfx941", "gfx942"]) and agprs.num_reg_contiguous == 4

                for j in range(len(vgprs.gl_offset_d)):
                    if use_pipelined_epilogue:
                        skip_col_lbl = lbl(f"skip_gw_min_zero_col_{j}")
                        if needs_boundary_check_n:
                            with alloc_tmp_sgpr(1) as stmp:
                                col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                                context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                                context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                                context.s_cbranch_scc1(skip_col_lbl)

                        col_buf_base = epilogue_pool_base + (j % 2) * wt0 * agprs.num_reg_per_thread
                        for i in range(wt0):
                            for r in range(agprs.num_reg_per_thread):
                                context.v_accvgpr_read_b32(
                                    Vgpr(col_buf_base + i * agprs.num_reg_per_thread + r),
                                    AccVgpr(agprs.arpgs[j][i] + r),
                                )
                        for i in range(wt0):
                            for r in range(agprs.num_reg_per_thread):
                                context.v_mul_f32(
                                    Vgpr(col_buf_base + i * agprs.num_reg_per_thread + r),
                                    Vgpr(col_buf_base + i * agprs.num_reg_per_thread + r),
                                    Sgpr(sgprs.alpha),
                                )
                        for i in range(wt0):
                            for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                                d_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                                context.buffer_store_inst(agprs.num_reg_contiguous, nt=use_nt)(
                                    VgprRange(col_buf_base + i * agprs.num_reg_per_thread + l, agprs.num_reg_contiguous),
                                    Vgpr(base_voffset_d),
                                    SgprRange(sgprs.srd_d, 4),
                                    Sgpr(gw_offset_d),
                                    d_offset,
                                )
                        if needs_boundary_check_n:
                            context.label(skip_col_lbl)
                    else:
                        for i in range(len(vgprs.gl_offset_d[j])):
                            skip_lbl = lbl(f"skip_gw_min_zero_{i}_{j}")
                            needs_boundary_check = needs_boundary_check_m or needs_boundary_check_n
                            if needs_boundary_check_m:
                                with alloc_tmp_sgpr(1) as stmp:
                                    context.s_add_i32(stmp, Sgpr(sgprs.row_idx), i * config.wave_group[0] * config.mfma[0])
                                    context.s_cmp_ge_u32(stmp, Sgpr(sgprs.m))
                                    context.s_cbranch_scc1(skip_lbl)
                            if needs_boundary_check_n:
                                with alloc_tmp_sgpr(1) as stmp:
                                    col_base = ((j // vwb) * config.wave_group[1] * config.mfma[1] * vwb + (j % vwb)) if vwb > 1 else (j * config.wave_group[1] * config.mfma[1])
                                    context.s_add_i32(stmp, Sgpr(sgprs.col_idx), col_base)
                                    context.s_cmp_ge_u32(stmp, Sgpr(sgprs.n))
                                    context.s_cbranch_scc1(skip_lbl)

                            for r in range(agprs.num_reg_per_thread):
                                context.v_accvgpr_read_b32(
                                    Vgpr(vgprs.valu_acc[j][i] + r), AccVgpr(agprs.arpgs[j][i] + r)
                                )

                            for r in range(agprs.num_reg_per_thread):
                                context.v_mul_f32(
                                    Vgpr(vgprs.valu_acc[j][i] + r),
                                    Vgpr(vgprs.valu_acc[j][i] + r),
                                    Sgpr(sgprs.alpha),
                                )

                            for l in range(0, agprs.num_reg_per_thread, agprs.num_reg_contiguous):
                                d_offset = i * row_step_bytes + (l // agprs.num_reg_contiguous) * chunk_step_bytes
                                context.buffer_store_inst(agprs.num_reg_contiguous, nt=use_nt)(
                                    VgprRange(vgprs.valu_acc[j][i] + l, agprs.num_reg_contiguous),
                                    Vgpr(base_voffset_d),
                                    SgprRange(sgprs.srd_d, 4),
                                    Sgpr(gw_offset_d),
                                    d_offset,
                                )

                            if needs_boundary_check:
                                context.label(skip_lbl)

                    if j < len(vgprs.gl_offset_d) - 1:
                        if vwb > 1 and (j + 1) % vwb == 0:
                            context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d_jump)
                        else:
                            context.s_add_i32(Sgpr(gw_offset_d), Sgpr(gw_offset_d), stmp_col_d)

            context.label(lbl("gw_min_end"))
            context.s_waitcnt(vmcnt=0)
        if opt.gw == 0:
            gw_naive()
        else:
            gw_vgpr_minimized()

        context.s_endpgm()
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
