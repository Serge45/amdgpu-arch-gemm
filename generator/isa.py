from __future__ import annotations
from typing import Optional, List, Tuple, Dict
from io import StringIO
from enum import Enum
import math
import yaml
from generator.target_spec import TargetSpec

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


class WorkgroupId(Enum):
    """GFX12 workgroup IDs with only X and Y enabled in the descriptor."""

    X = "ttmp9"
    Y = "ttmp7"

    def __str__(self):
        return self.value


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
    def __init__(self, name: str, args: FunctionArgumentList, target: TargetSpec | None = None):
        self.name = name
        self.target = target
        self.kernarg_segment_size = 0
        self.group_segment_fixed_size = 0
        self.private_segment_fixed_size = 0
        self.kernarg_segment_align = 8
        self.wavefront_size = target.wavefront_size if target is not None else 64
        self.workgroup_size = 256
        self.workgroup_id_dims = 3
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
        next_free_vgpr = self.vgpr_count
        if self.target is not None and self.target.isa_dialect == "gfx12":
            if self.agpr_count:
                raise ValueError("gfx12 kernels cannot use AGPRs")
            register_directives = (
                f"  .amdhsa_wavefront_size32 {int(self.wavefront_size == 32)}\n"
                f"  .amdhsa_kernarg_size {self.argument_num_bytes}"
            )
        else:
            accum_offset = max((self.vgpr_count + 3) // 4 * 4, 4)
            if self.agpr_count:
                next_free_vgpr = accum_offset + self.agpr_count
            register_directives = f"  .amdhsa_accum_offset {accum_offset}"
        return f"""
.rodata
.p2align 6
.amdhsa_kernel {self.name}
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z {int(self.workgroup_id_dims == 3)}
{register_directives}
  .amdhsa_group_segment_fixed_size {self.group_segment_fixed_size}
  .amdhsa_next_free_vgpr {next_free_vgpr}
  .amdhsa_next_free_sgpr {self.sgpr_count}
.end_amdhsa_kernel
"""

    def to_metadata_dict(self):
        args = self.normalized_args()
        metadata = {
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
        if self.target is not None and self.target.isa_dialect == "gfx12":
            del metadata[".agpr_count"]
        return metadata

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
    def __init__(self, target: TargetSpec | None = None):
        self.target = target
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
    def _emit_global_memory(self, mnemonic, first, second, const_offset, sbase):
        base = "off" if sbase is None else str(sbase)
        self.instructions.append([
            lambda: f"{mnemonic} {first}, {second}, {base} offset:{const_offset}",
            first, second, const_offset, sbase,
        ])

    @count_gprs
    def _emit_ds_memory(self, mnemonic, first, second, const_offset):
        self.instructions.append([
            lambda: f"{mnemonic} {first}, {second} offset:{const_offset}",
            first, second, const_offset,
        ])

    def global_load_b32(self, dst: Vgpr, addr: Vgpr | VgprRange, const_offset: int = 0, sbase: SgprRange | None = None):
        self._emit_global_memory("global_load_b32", dst, addr, const_offset, sbase)

    def global_load_b64(self, dst: VgprRange, addr: Vgpr | VgprRange, const_offset: int = 0, sbase: SgprRange | None = None):
        self._emit_global_memory("global_load_b64", dst, addr, const_offset, sbase)

    def global_load_b128(self, dst: VgprRange, addr: Vgpr | VgprRange, const_offset: int = 0, sbase: SgprRange | None = None):
        self._emit_global_memory("global_load_b128", dst, addr, const_offset, sbase)

    def global_store_b16(self, addr, data, const_offset=0, sbase=None):
        self._emit_global_memory("global_store_b16", addr, data, const_offset, sbase)

    @count_gprs
    def v_swap_b32(self, first: Vgpr, second: Vgpr):
        self.instructions.append([lambda: f"v_swap_b32 {first}, {second}", first, second])

    def global_store_b32(self, addr: Vgpr | VgprRange, data: Vgpr, const_offset: int = 0, sbase: SgprRange | None = None):
        self._emit_global_memory("global_store_b32", addr, data, const_offset, sbase)

    def global_store_b64(self, addr: Vgpr | VgprRange, data: VgprRange, const_offset: int = 0, sbase: SgprRange | None = None):
        self._emit_global_memory("global_store_b64", addr, data, const_offset, sbase)

    def global_store_b128(self, addr: Vgpr | VgprRange, data: VgprRange, const_offset: int = 0, sbase: SgprRange | None = None):
        self._emit_global_memory("global_store_b128", addr, data, const_offset, sbase)

    def ds_load_b32(self, dst: Vgpr, voffset: Vgpr, const_offset: int = 0):
        self._emit_ds_memory("ds_load_b32", dst, voffset, const_offset)

    def ds_load_b64(self, dst: VgprRange, voffset: Vgpr, const_offset: int = 0):
        self._emit_ds_memory("ds_load_b64", dst, voffset, const_offset)

    def ds_load_b128(self, dst: VgprRange, voffset: Vgpr, const_offset: int = 0):
        self._emit_ds_memory("ds_load_b128", dst, voffset, const_offset)

    def ds_store_b32(self, voffset: Vgpr, data: Vgpr, const_offset: int = 0):
        self._emit_ds_memory("ds_store_b32", voffset, data, const_offset)

    def ds_store_b64(self, voffset: Vgpr, data: VgprRange, const_offset: int = 0):
        self._emit_ds_memory("ds_store_b64", voffset, data, const_offset)

    def ds_store_b128(self, voffset: Vgpr, data: VgprRange, const_offset: int = 0):
        self._emit_ds_memory("ds_store_b128", voffset, data, const_offset)

    @count_gprs
    def buffer_load_dword(
        self,
        dst: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
        sc0: bool = False,
        sc1: bool = False,
        glc: bool = False,
        slc: bool = False,
    ):
        sc_str = (" glc" if glc else "") + (" slc" if slc else "") + (" sc0" if sc0 else "") + (" sc1" if sc1 else "")
        self.instructions.append(
            [
                lambda: f"buffer_load_dword {str(dst)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}{sc_str}",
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
        sc0: bool = False,
        sc1: bool = False,
        glc: bool = False,
        slc: bool = False,
    ):
        sc_str = (" glc" if glc else "") + (" slc" if slc else "") + (" sc0" if sc0 else "") + (" sc1" if sc1 else "")
        self.instructions.append(
            [
                lambda: f"buffer_load_dwordx4 {str(dst)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}{sc_str}",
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
    def buffer_load_ushort(
        self,
        dst: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self.instructions.append(
            [
                lambda: f"buffer_load_ushort {str(dst)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}",
                dst,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    @count_gprs
    def buffer_load_ubyte(
        self,
        dst: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self.instructions.append(
            [
                lambda: f"buffer_load_ubyte {str(dst)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}",
                dst,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    @count_gprs
    def buffer_store_dword(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
        nt: bool = False,
        sc0: bool = False,
        sc1: bool = False,
        glc: bool = False,
        slc: bool = False,
    ):
        nt_str = " nt" if nt else ""
        sc_str = (" glc" if glc else "") + (" slc" if slc else "") + (" sc0" if sc0 else "") + (" sc1" if sc1 else "")
        self.instructions.append(
            [
                lambda: f"buffer_store_dword {str(data)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}{nt_str}{sc_str}",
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
        sc0: bool = False,
        sc1: bool = False,
        glc: bool = False,
        slc: bool = False,
    ):
        nt_str = " nt" if nt else ""
        sc_str = (" glc" if glc else "") + (" slc" if slc else "") + (" sc0" if sc0 else "") + (" sc1" if sc1 else "")
        self.instructions.append(
            [
                lambda: f"buffer_store_dwordx4 {str(data)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}{nt_str}{sc_str}",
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
    def buffer_store_short(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self.instructions.append(
            [
                lambda: f"buffer_store_short {str(data)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}",
                data,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

    @count_gprs
    def buffer_store_byte(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self.instructions.append(
            [
                lambda: f"buffer_store_byte {str(data)}, {str(voffset)}, {str(srd)}, {str(soffset)} offen offset:{const_offset}",
                data,
                voffset,
                srd,
                soffset,
                const_offset,
            ]
        )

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
    def ds_read_u16(self, dst: Vgpr, voffset: Vgpr, const_offset: int = 0):
        self.instructions.append(
            [
                lambda: f"ds_read_u16 {str(dst)}, {str(voffset)}, offset:{const_offset}",
                dst,
                voffset,
                const_offset,
            ]
        )

    @count_gprs
    def ds_bpermute_b32(self, dst: Vgpr, addr: Vgpr, data: Vgpr):
        self.instructions.append(
            [
                lambda: f"ds_bpermute_b32 {str(dst)}, {str(addr)}, {str(data)}",
                dst,
                addr,
                data,
            ]
        )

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
    def s_mov_b32(self, dst: Sgpr, src: Sgpr | WorkgroupId | int | float):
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
    def s_add_u32(self, dst: Sgpr, src0: Sgpr, src1: int | Sgpr):
        self.instructions.append(
            [lambda: f"s_add_u32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def s_addc_u32(self, dst: Sgpr, src0: Sgpr, src1: int | Sgpr):
        self.instructions.append(
            [lambda: f"s_addc_u32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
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

    def _emit_wait_counter(self, mnemonic, count):
        if not 0 <= count <= 0xFFFF:
            raise ValueError("wait counter immediate must be an unsigned 16-bit integer")
        self.instructions.append([lambda: f"{mnemonic} {count}", count])

    def s_wait_loadcnt(self, count: int):
        self._emit_wait_counter("s_wait_loadcnt", count)

    def s_wait_dscnt(self, count: int):
        self._emit_wait_counter("s_wait_dscnt", count)

    def s_wait_storecnt(self, count: int):
        self._emit_wait_counter("s_wait_storecnt", count)

    def s_wait_samplecnt(self, count: int):
        self._emit_wait_counter("s_wait_samplecnt", count)

    def s_wait_kmcnt(self, count: int):
        self._emit_wait_counter("s_wait_kmcnt", count)

    def s_barrier_signal(self):
        self.instructions.append([lambda: "s_barrier_signal -1"])

    def s_barrier_wait(self):
        self.instructions.append([lambda: "s_barrier_wait -1"])

    @count_gprs
    def s_load_b128(self, dst: SgprRange, base: SgprRange, const_offset: int = 0):
        self.instructions.append([
            lambda: f"s_load_b128 {dst}, {base}, {const_offset}", dst, base, const_offset,
        ])

    @count_gprs
    def s_load_b32(self, dst: Sgpr, base: SgprRange, const_offset: int = 0):
        self.instructions.append([
            lambda: f"s_load_b32 {dst}, {base}, {const_offset}", dst, base, const_offset,
        ])

    @count_gprs
    def v_cmpx_gt_u32(self, limit: Sgpr, row: Vgpr):
        self.instructions.append([lambda: f"v_cmpx_gt_u32 {limit}, {row}", limit, row])

    def restore_wave32_exec(self):
        """Restore all lanes after a memory predicate in a full Wave32."""
        self.instructions.append([lambda: "s_mov_b32 exec_lo, -1", "exec_lo", -1])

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

    def s_cbranch_vccz(self, name: str):
        self.instructions.append([lambda: f"s_cbranch_vccz {self.label_name(name)}", name])

    def s_branch(self, name: str):
        self.instructions.append([lambda: f"s_branch {self.label_name(name)}", name])

    def s_barrier(self):
        self.instructions.append([lambda: "s_barrier"])

    def s_setprio(self, prio: int):
        assert 0 <= prio <= 3, f"s_setprio priority must be in [0, 3], got {prio}"
        self.instructions.append([lambda: f"s_setprio {prio}", prio])

    def s_nop(self, imm: int = 0):
        self.instructions.append([lambda: f"s_nop {imm}", imm])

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
    def v_xor_b32(
        self, dst: Vgpr, src0: Vgpr | Sgpr | int, src1: Sgpr | Vgpr | int
    ):
        self.instructions.append(
            [lambda: f"v_xor_b32 {str(dst)}, {str(src0)}, {str(src1)}", dst, src0, src1]
        )

    @count_gprs
    def v_cmp_gt_u32(self, src0: Sgpr | Vgpr | int, vsrc1: Vgpr):
        self.instructions.append(
            [lambda: f"v_cmp_gt_u32 vcc, {str(src0)}, {str(vsrc1)}", src0, vsrc1]
        )

    @count_gprs
    def v_cmp_gt_f32(self, src0: Sgpr | Vgpr | int | float, vsrc1: Vgpr):
        self.instructions.append(
            [lambda: f"v_cmp_gt_f32 vcc, {str(src0)}, {str(vsrc1)}", src0, vsrc1]
        )

    @count_gprs
    def v_cmp_lt_u32(self, src0: Sgpr | Vgpr | int, vsrc1: Vgpr):
        self.instructions.append(
            [lambda: f"v_cmp_lt_u32 vcc, {str(src0)}, {str(vsrc1)}", src0, vsrc1]
        )

    @count_gprs
    def v_cndmask_b32(
        self, dst: Vgpr, src0: Sgpr | Vgpr | int, vsrc1: Vgpr
    ):
        self.instructions.append(
            [
                lambda: f"v_cndmask_b32 {str(dst)}, {str(src0)}, {str(vsrc1)}, vcc",
                dst,
                src0,
                vsrc1,
            ]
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
    def v_mul_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        self.instructions.append(
            [
                lambda: f"v_mul_f32 {str(dst)}, {str(src0)}, {str(src1)}",
                dst,
                src0,
                src1,
            ]
        )

    @count_gprs
    def v_add_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        self.instructions.append(
            [
                lambda: f"v_add_f32 {str(dst)}, {str(src0)}, {str(src1)}",
                dst,
                src0,
                src1,
            ]
        )

    @count_gprs
    def v_sub_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        self.instructions.append(
            [
                lambda: f"v_sub_f32 {str(dst)}, {str(src0)}, {str(src1)}",
                dst,
                src0,
                src1,
            ]
        )

    @count_gprs
    def v_max_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        self.instructions.append(
            [
                lambda: f"v_max_f32 {str(dst)}, {str(src0)}, {str(src1)}",
                dst,
                src0,
                src1,
            ]
        )

    @count_gprs
    def v_exp_f32(self, dst: Vgpr, src: Vgpr | Sgpr | float):
        self.instructions.append(
            [
                lambda: f"v_exp_f32 {str(dst)}, {str(src)}",
                dst,
                src,
            ]
        )

    @count_gprs
    def v_rcp_f32(self, dst: Vgpr, src: Vgpr | Sgpr | float):
        self.instructions.append(
            [
                lambda: f"v_rcp_f32 {str(dst)}, {str(src)}",
                dst,
                src,
            ]
        )

    @count_gprs
    def v_cvt_pkrtz_f16_f32(self, dst: Vgpr, src0: Vgpr, src1: Vgpr):
        self.instructions.append(
            [
                lambda: f"v_cvt_pkrtz_f16_f32 {str(dst)}, {str(src0)}, {str(src1)}",
                dst,
                src0,
                src1,
            ]
        )

    @count_gprs
    def v_cvt_pk_fp8_f32(self, dst: Vgpr, src0: Vgpr, src1: Vgpr, word_sel: int = 0):
        op_sel = " op_sel:[0,0,1]" if word_sel else ""
        self.instructions.append(
            [
                lambda: f"v_cvt_pk_fp8_f32 {str(dst)}, {str(src0)}, {str(src1)}{op_sel}",
                dst,
                src0,
                src1,
                word_sel,
            ]
        )

    @count_gprs
    def v_cvt_pk_f32_fp8(self, dst: VgprRange, src: Vgpr, word_sel: int = 0):
        assert dst.size == 2 and dst.index % 2 == 0, (
            f"v_cvt_pk_f32_fp8 requires even-aligned 2-VGPR dst, got {dst}"
        )
        if word_sel:
            emitter = lambda: f"v_cvt_pk_f32_fp8_sdwa {str(dst)}, {str(src)} src0_sel:WORD_1"
        else:
            emitter = lambda: f"v_cvt_pk_f32_fp8 {str(dst)}, {str(src)}"
        self.instructions.append([emitter, dst, src, word_sel])

    @count_gprs
    def v_cvt_f32_f16(self, dst: Vgpr, src: Vgpr):
        self.instructions.append(
            [
                lambda: f"v_cvt_f32_f16 {str(dst)}, {str(src)}",
                dst,
                src,
            ]
        )

    @count_gprs
    def v_cvt_f32_i32(self, dst: Vgpr, src: Vgpr):
        self.instructions.append(
            [
                lambda: f"v_cvt_f32_i32 {str(dst)}, {str(src)}",
                dst,
                src,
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
    def _emit_wmma(self, mnemonic, dst, a, b, c, input_vgprs):
        operands = (dst, a, b, c)
        if any(
            not isinstance(reg, VgprRange) or reg.size != size
            for reg, size in zip(operands, (8, input_vgprs, input_vgprs, 8))
        ):
            raise ValueError(f"{mnemonic} requires VGPR ranges of sizes 8, {input_vgprs}, {input_vgprs}, 8")
        self.instructions.append([lambda: f"{mnemonic} {dst}, {a}, {b}, {c}", *operands])

    def v_wmma_f32_16x16x16_bf16(self, dst: VgprRange, a: VgprRange, b: VgprRange, c: VgprRange):
        self._emit_wmma("v_wmma_f32_16x16x16_bf16", dst, a, b, c, 4)

    def v_wmma_f32_16x16x16_fp8_fp8(self, dst: VgprRange, a: VgprRange, b: VgprRange, c: VgprRange):
        self._emit_wmma("v_wmma_f32_16x16x16_fp8_fp8", dst, a, b, c, 2)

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
    def v_mfma_f32_32x32x8bf16_1k(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x8bf16_1k {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_16x16x16bf16_1k(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x16bf16_1k {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_32x32x16_fp8_fp8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x16_fp8_fp8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_16x16x32_fp8_fp8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x32_fp8_fp8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_32x32x16_bf8_bf8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x16_bf8_bf8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_16x16x32_bf8_bf8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x32_bf8_bf8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_32x32x16_fp8_bf8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x16_fp8_bf8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_16x16x32_fp8_bf8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x32_fp8_bf8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_32x32x16_bf8_fp8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x16_bf8_fp8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_16x16x32_bf8_fp8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x32_bf8_fp8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_32x32x4_xf32(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_32x32x4_xf32 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_f32_16x16x8_xf32(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_f32_16x16x8_xf32 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_i32_32x32x16_i8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_i32_32x32x16_i8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    @count_gprs
    def v_mfma_i32_16x16x32_i8(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        self.instructions.append(
            [
                lambda: f"v_mfma_i32_16x16x32_i8 {str(acc)}, {str(a)}, {str(b)}, {str(c)}",
                acc,
                a,
                b,
                c,
            ]
        )

    def v_wmma_f32_16x16x16_f16(
        self, dst: VgprRange, src0: VgprRange, src1: VgprRange, src2: VgprRange
    ):
        if self.target is not None and self.target.isa_dialect == "gfx12":
            self._emit_wmma("v_wmma_f32_16x16x16_f16", dst, src0, src1, src2, 4)
            return
        self._emit_legacy_wmma_f16(dst, src0, src1, src2)

    @count_gprs
    def _emit_legacy_wmma_f16(self, dst, src0, src1, src2):
        self.instructions.append(
            [
                lambda: f"v_wmma_f32_16x16x16_f16 {str(dst)}, {str(src0)}, {str(src1)}, {str(src2)}",
                dst,
                src0,
                src1,
                src2,
            ]
        )

    def mfma_inst(self, mfma: Tuple[int, int, int, int], dtype=None, b_dtype=None):
        is_bf16 = dtype is not None and int(dtype) == 2
        if mfma == (16, 16, 1, 4):
            return self.v_mfma_f32_16x16x4f32
        elif mfma == (32, 32, 1, 2):
            return self.v_mfma_f32_32x32x2f32
        elif mfma == (32, 32, 1, 4):
            return self.v_mfma_f32_32x32x4_xf32
        elif mfma == (32, 32, 1, 8):
            return self.v_mfma_f32_32x32x8bf16_1k if is_bf16 else self.v_mfma_f32_32x32x8f16
        elif mfma == (16, 16, 1, 8):
            return self.v_mfma_f32_16x16x8_xf32
        elif mfma == (16, 16, 1, 16):
            return self.v_mfma_f32_16x16x16bf16_1k if is_bf16 else self.v_mfma_f32_16x16x16f16
        elif mfma == (32, 32, 1, 16):
            if dtype is not None and int(dtype) == 3:
                return self.v_mfma_i32_32x32x16_i8
            a_dt = 4 if dtype is None else int(dtype)
            b_dt = a_dt if b_dtype is None else int(b_dtype)
            return {
                (4, 4): self.v_mfma_f32_32x32x16_fp8_fp8,
                (5, 5): self.v_mfma_f32_32x32x16_bf8_bf8,
                (4, 5): self.v_mfma_f32_32x32x16_fp8_bf8,
                (5, 4): self.v_mfma_f32_32x32x16_bf8_fp8,
            }[(a_dt, b_dt)]
        elif mfma == (16, 16, 1, 32):
            if dtype is not None and int(dtype) == 3:
                return self.v_mfma_i32_16x16x32_i8
            a_dt = 4 if dtype is None else int(dtype)
            b_dt = a_dt if b_dtype is None else int(b_dtype)
            return {
                (4, 4): self.v_mfma_f32_16x16x32_fp8_fp8,
                (5, 5): self.v_mfma_f32_16x16x32_bf8_bf8,
                (4, 5): self.v_mfma_f32_16x16x32_fp8_bf8,
                (5, 4): self.v_mfma_f32_16x16x32_bf8_fp8,
            }[(a_dt, b_dt)]
        assert False, f"Unsupported mfma shape: {mfma}"

    @count_gprs
    def v_readfirstlane_b32(self, dst: Sgpr, src: Vgpr):
        self.instructions.append(
            [lambda: f"v_readfirstlane_b32 {str(dst)}, {str(src)}", dst, src]
        )

    @count_gprs
    def s_sleep(self, imm: int):
        self.instructions.append([lambda: f"s_sleep {imm}", imm])

    @count_gprs
    def s_long_branch(self, sgpr_tri: SgprRange, label: str):
        even_idx = sgpr_tri.index + (sgpr_tri.index % 2)
        pair = SgprRange(even_idx, 2)
        lo = Sgpr(even_idx)
        hi = Sgpr(even_idx + 1)
        self.instructions.append(
            [
                lambda: (
                    f"s_getpc_b64 {str(pair)}\n"
                    f"s_add_u32 {str(lo)}, {str(lo)}, label_{label}@rel32@lo+4\n"
                    f"s_addc_u32 {str(hi)}, {str(hi)}, label_{label}@rel32@hi+4\n"
                    f"s_setpc_b64 {str(pair)}"
                ),
                pair,
                label,
            ]
        )

    def materialize(self):
        return "\n".join([inst[0]() for inst in self.instructions])


def gpu_function(func):
    def wrapper(context, *args, **kwargs):
        if context is None:
            context = GpuContext()
        return func(context, *args, **kwargs)

    return wrapper


