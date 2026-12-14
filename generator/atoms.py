from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple, Type, Union, Optional
from generator.isa import (
    GpuContext,
    Vgpr,
    Sgpr,
    AccVgpr,
    VgprRange,
    SgprRange,
    AccVgprRange,
)
from generator.config import DataType


class MMAAtom(ABC):
    """
    Abstract base class for matrix multiplication-accumulation hardware instructions.
    Encapsulates operand shapes, thread coordinate mapping, latencies, and instruction emission.
    """
    name: str
    shape: Tuple[int, int, int, int]  # (m, n, k, num_sub_k)
    dtype_a: DataType
    dtype_b: DataType
    dtype_c: DataType
    dest_reg_type: Type[Union[AccVgpr, Vgpr]]
    exec_cycles: int
    issue_cycles: int

    @property
    def num_acc_regs(self) -> int:
        """Number of accumulator registers per thread required for one atom execution."""
        return (self.shape[0] * self.shape[1]) // 64

    @abstractmethod
    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        """
        Returns (row, col) coordinates within the atom tile held by thread_id for Matrix A.
        """
        pass

    @abstractmethod
    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        """
        Returns (row, col) coordinates within the atom tile held by thread_id for Matrix B.
        """
        pass

    @abstractmethod
    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        """
        Emits the assembly instruction into GpuContext.
        """
        pass


class MFMA_F32_32x32x2_F32(MMAAtom):
    """
    CDNA v_mfma_f32_32x32x2f32 instruction.
    Computes a 32x32x2 matrix tile for FP32.
    """
    name = "v_mfma_f32_32x32x2f32"
    shape = (32, 32, 1, 2)
    dtype_a = DataType.FP32
    dtype_b = DataType.FP32
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 16
    issue_cycles = 2

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        # t_row = thread_id & (mfma_m - 1), t_col = thread_id // mfma_m
        return thread_id & 31, thread_id // 32

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        # For Matrix B: t_row = thread_id // mfma_n, t_col = thread_id & (mfma_n - 1)
        return thread_id // 32, thread_id & 31

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_32x32x2f32(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x4_F32(MMAAtom):
    """
    CDNA v_mfma_f32_16x16x4f32 instruction.
    Computes a 16x16x4 matrix tile for FP32.
    """
    name = "v_mfma_f32_16x16x4f32"
    shape = (16, 16, 1, 4)
    dtype_a = DataType.FP32
    dtype_b = DataType.FP32
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 16
    issue_cycles = 2

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        return thread_id & 15, thread_id // 16

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        return thread_id // 16, thread_id & 15

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_16x16x4f32(dst, src_a, src_b, src_c)


class MFMA_F32_32x32x8_F16(MMAAtom):
    """
    CDNA v_mfma_f32_32x32x8f16 instruction.
    Computes a 32x32x8 matrix tile for FP16 inputs with FP32 accumulation.
    """
    name = "v_mfma_f32_32x32x8f16"
    shape = (32, 32, 1, 8)
    dtype_a = DataType.FP16
    dtype_b = DataType.FP16
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 16
    issue_cycles = 2

    @property
    def num_acc_regs(self) -> int:
        return (self.shape[0] * self.shape[1]) // 64

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        # row: 0..31, col_base: 0 or 4 (each thread holds 4 consecutive FP16 along K)
        return thread_id & 31, (thread_id // 32) * 4

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        # row_base: 0 or 4, col: 0..31
        return (thread_id // 32) * 4, thread_id & 31

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_32x32x8f16(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x16_F16(MMAAtom):
    """
    CDNA v_mfma_f32_16x16x16f16 instruction.
    Computes a 16x16x16 matrix tile for FP16 inputs with FP32 accumulation.
    """
    name = "v_mfma_f32_16x16x16f16"
    shape = (16, 16, 1, 16)
    dtype_a = DataType.FP16
    dtype_b = DataType.FP16
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 16
    issue_cycles = 1

    @property
    def num_acc_regs(self) -> int:
        return (self.shape[0] * self.shape[1]) // 64

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        # row: 0..15, col_base: 0, 4, 8, 12 (each thread holds 4 consecutive FP16 along K)
        return thread_id & 15, (thread_id // 16) * 4

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        # row_base: 0, 4, 8, 12, col: 0..15
        return (thread_id // 16) * 4, thread_id & 15

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_16x16x16f16(dst, src_a, src_b, src_c)


class MFMA_F32_32x32x8_BF16(MFMA_F32_32x32x8_F16):
    """
    CDNA v_mfma_f32_32x32x8bf16_1k instruction.
    Computes a 32x32x8 matrix tile for BF16 inputs with FP32 accumulation.
    """
    name = "v_mfma_f32_32x32x8bf16_1k"
    dtype_a = DataType.BF16
    dtype_b = DataType.BF16
    dtype_c = DataType.FP32

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_32x32x8bf16_1k(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x16_BF16(MFMA_F32_16x16x16_F16):
    """
    CDNA v_mfma_f32_16x16x16bf16_1k instruction.
    Computes a 16x16x16 matrix tile for BF16 inputs with FP32 accumulation.
    """
    name = "v_mfma_f32_16x16x16bf16_1k"
    dtype_a = DataType.BF16
    dtype_b = DataType.BF16
    dtype_c = DataType.FP32

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_16x16x16bf16_1k(dst, src_a, src_b, src_c)


class MFMA_F32_32x32x16_FP8(MMAAtom):
    """
    CDNA3 v_mfma_f32_32x32x16_fp8_fp8 instruction.
    Computes a 32x32x16 matrix tile for FP8 (E4M3FNUZ) inputs with FP32 accumulation.
    """
    name = "v_mfma_f32_32x32x16_fp8_fp8"
    shape = (32, 32, 1, 16)
    dtype_a = DataType.FP8
    dtype_b = DataType.FP8
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 32
    issue_cycles = 4

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        return thread_id & 31, (thread_id // 32) * 8

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        return (thread_id // 32) * 8, thread_id & 31

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_32x32x16_fp8_fp8(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x32_FP8(MMAAtom):
    """
    CDNA3 v_mfma_f32_16x16x32_fp8_fp8 instruction.
    Computes a 16x16x32 matrix tile for FP8 (E4M3FNUZ) inputs with FP32 accumulation.
    """
    name = "v_mfma_f32_16x16x32_fp8_fp8"
    shape = (16, 16, 1, 32)
    dtype_a = DataType.FP8
    dtype_b = DataType.FP8
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 16
    issue_cycles = 2

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        return thread_id & 15, (thread_id // 16) * 8

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        return (thread_id // 16) * 8, thread_id & 15

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[AccVgpr, Vgpr, AccVgprRange, VgprRange],
    ):
        ctx.v_mfma_f32_16x16x32_fp8_fp8(dst, src_a, src_b, src_c)


class MFMA_F32_32x32x16_BF8(MFMA_F32_32x32x16_FP8):
    name = "v_mfma_f32_32x32x16_bf8_bf8"
    dtype_a = DataType.BF8
    dtype_b = DataType.BF8

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_32x32x16_bf8_bf8(dst, src_a, src_b, src_c)


class MFMA_F32_32x32x16_FP8_BF8(MFMA_F32_32x32x16_FP8):
    name = "v_mfma_f32_32x32x16_fp8_bf8"
    dtype_a = DataType.FP8
    dtype_b = DataType.BF8

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_32x32x16_fp8_bf8(dst, src_a, src_b, src_c)


class MFMA_F32_32x32x16_BF8_FP8(MFMA_F32_32x32x16_FP8):
    name = "v_mfma_f32_32x32x16_bf8_fp8"
    dtype_a = DataType.BF8
    dtype_b = DataType.FP8

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_32x32x16_bf8_fp8(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x32_BF8(MFMA_F32_16x16x32_FP8):
    name = "v_mfma_f32_16x16x32_bf8_bf8"
    dtype_a = DataType.BF8
    dtype_b = DataType.BF8

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_16x16x32_bf8_bf8(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x32_FP8_BF8(MFMA_F32_16x16x32_FP8):
    name = "v_mfma_f32_16x16x32_fp8_bf8"
    dtype_a = DataType.FP8
    dtype_b = DataType.BF8

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_16x16x32_fp8_bf8(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x32_BF8_FP8(MFMA_F32_16x16x32_FP8):
    name = "v_mfma_f32_16x16x32_bf8_fp8"
    dtype_a = DataType.BF8
    dtype_b = DataType.FP8

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_16x16x32_bf8_fp8(dst, src_a, src_b, src_c)


class MFMA_F32_32x32x4_XF32(MMAAtom):
    """
    CDNA3 v_mfma_f32_32x32x4_xf32 instruction (TF32).
    """
    name = "v_mfma_f32_32x32x4_xf32"
    shape = (32, 32, 1, 4)
    dtype_a = DataType.TF32
    dtype_b = DataType.TF32
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 32
    issue_cycles = 4

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        return thread_id & 31, (thread_id // 32) * 2

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        return (thread_id // 32) * 2, thread_id & 31

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_32x32x4_xf32(dst, src_a, src_b, src_c)


class MFMA_F32_16x16x8_XF32(MMAAtom):
    """
    CDNA3 v_mfma_f32_16x16x8_xf32 instruction (TF32).
    """
    name = "v_mfma_f32_16x16x8_xf32"
    shape = (16, 16, 1, 8)
    dtype_a = DataType.TF32
    dtype_b = DataType.TF32
    dtype_c = DataType.FP32
    dest_reg_type = AccVgpr
    exec_cycles = 16
    issue_cycles = 2

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        return thread_id & 15, (thread_id // 16) * 2

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        return (thread_id // 16) * 2, thread_id & 15

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_f32_16x16x8_xf32(dst, src_a, src_b, src_c)


class MFMA_I32_32x32x16_I8(MFMA_F32_32x32x16_FP8):
    """CDNA3 v_mfma_i32_32x32x16_i8 instruction (INT8)."""
    name = "v_mfma_i32_32x32x16_i8"
    dtype_a = DataType.INT8
    dtype_b = DataType.INT8
    dtype_c = DataType.INT32

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_i32_32x32x16_i8(dst, src_a, src_b, src_c)


class MFMA_I32_16x16x32_I8(MFMA_F32_16x16x32_FP8):
    """CDNA3 v_mfma_i32_16x16x32_i8 instruction (INT8)."""
    name = "v_mfma_i32_16x16x32_i8"
    dtype_a = DataType.INT8
    dtype_b = DataType.INT8
    dtype_c = DataType.INT32

    def emit(self, ctx, dst, src_a, src_b, src_c):
        ctx.v_mfma_i32_16x16x32_i8(dst, src_a, src_b, src_c)


class WMMA_F32_16x16x16_F16(MMAAtom):
    """
    RDNA 3/4 v_wmma_f32_16x16x16_f16 instruction.
    Computes a 16x16x16 matrix tile using Wave32 (32 threads per wave).
    Inputs are FP16, output accumulator is FP32 stored in ordinary VGPRs (no AGPR).
    """
    name = "v_wmma_f32_16x16x16_f16"
    shape = (16, 16, 1, 16)
    dtype_a = DataType.FP16
    dtype_b = DataType.FP16
    dtype_c = DataType.FP32
    dest_reg_type = Vgpr  # RDNA uses VGPR directly, no AGPR
    exec_cycles = 16
    issue_cycles = 2

    @property
    def num_acc_regs(self) -> int:
        return (self.shape[0] * self.shape[1]) // 32

    def get_thread_coords_a(self, thread_id: int) -> Tuple[int, int]:
        # thread_id: 0..31. Row = tid % 16, col = (tid // 16) * 8
        return thread_id % 16, (thread_id // 16) * 8

    def get_thread_coords_b(self, thread_id: int) -> Tuple[int, int]:
        # For Matrix B: col = tid % 16, row = (tid // 16) * 8
        return (thread_id // 16) * 8, thread_id % 16

    def emit(
        self,
        ctx: GpuContext,
        dst: Union[Vgpr, VgprRange],
        src_a: Union[Vgpr, VgprRange],
        src_b: Union[Vgpr, VgprRange],
        src_c: Union[Vgpr, VgprRange],
    ):
        ctx.v_wmma_f32_16x16x16_f16(dst, src_a, src_b, src_c)


class CopyAtom(ABC):
    """
    Abstract base class for data movement instructions (Global -> VGPR, LDS -> VGPR, VGPR -> LDS).
    """
    vector_dwords: int
    vector_bytes: int

    def __init__(self, vector_dwords: int):
        self.vector_dwords = vector_dwords
        self.vector_bytes = vector_dwords * 4


class BufferLoadAtom(CopyAtom):
    """
    Encapsulates global memory buffer_load operations (1, 2, or 4 dwords).
    """
    def emit(
        self,
        ctx: GpuContext,
        dst: Union[Vgpr, VgprRange],
        vaddr: Vgpr,
        srsrc: SgprRange,
        soffset: Union[Sgpr, int] = 0,
        offset: int = 0,
    ):
        if self.vector_dwords == 1:
            ctx.buffer_load_dword(dst, vaddr, srsrc, soffset, offset)
        elif self.vector_dwords == 2:
            ctx.buffer_load_dwordx2(dst, vaddr, srsrc, soffset, offset)
        elif self.vector_dwords == 4:
            ctx.buffer_load_dwordx4(dst, vaddr, srsrc, soffset, offset)
        else:
            raise ValueError(f"Unsupported buffer_load vector width: {self.vector_dwords}")


class DsWriteAtom(CopyAtom):
    """
    Encapsulates Local Data Share (LDS) write operations (32, 64, or 128 bits).
    """
    def emit(
        self,
        ctx: GpuContext,
        vaddr: Vgpr,
        vdata: Union[Vgpr, VgprRange],
        offset: int = 0,
    ):
        if self.vector_dwords == 1:
            ctx.ds_write_b32(vaddr, vdata, offset)
        elif self.vector_dwords == 2:
            ctx.ds_write_b64(vaddr, vdata, offset)
        elif self.vector_dwords == 4:
            ctx.ds_write_b128(vaddr, vdata, offset)
        else:
            raise ValueError(f"Unsupported ds_write vector width: {self.vector_dwords}")


class DsReadAtom(CopyAtom):
    """
    Encapsulates Local Data Share (LDS) read operations (32, 64, or 128 bits).
    """
    def emit(
        self,
        ctx: GpuContext,
        vdst: Union[Vgpr, VgprRange],
        vaddr: Vgpr,
        offset: int = 0,
        offset1: Optional[int] = None,
    ):
        if self.vector_dwords == 1:
            ctx.ds_read_b32(vdst, vaddr, offset)
        elif self.vector_dwords == 2:
            ctx.ds_read_b64(vdst, vaddr, offset)
        elif self.vector_dwords == 4:
            if offset1 is not None:
                ctx.ds_read2_b64(vdst, vaddr, offset, offset1)
            else:
                ctx.ds_read_b128(vdst, vaddr, offset)
        else:
            raise ValueError(f"Unsupported ds_read vector width: {self.vector_dwords}")


class DsRead2Atom(CopyAtom):
    """
    Encapsulates dual-address Local Data Share (LDS) read operations (ds_read2_b64).
    Loads two 64-bit values into 4 contiguous VGPRs using independent offset0 and offset1.
    """
    def __init__(self, vector_dwords: int = 4):
        super().__init__(vector_dwords=vector_dwords)

    def emit(
        self,
        ctx: GpuContext,
        vdst: Union[Vgpr, VgprRange],
        vaddr: Vgpr,
        offset0: int = 0,
        offset1: int = 0,
    ):
        ctx.ds_read2_b64(vdst, vaddr, offset0, offset1)
