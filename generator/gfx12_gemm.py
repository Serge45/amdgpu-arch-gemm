"""Shape-specialized Wave32 GEMM for contiguous A[M,K] and B[N,K]."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain

from generator.generator import generate_kernel_assembly
from generator.isa import FunctionArgument, FunctionMeta, GpuContext, Sgpr, SgprRange, Vgpr, VgprRange, WorkgroupId
from generator.target_spec import GFX1201, TargetSpec


@dataclass(frozen=True)
class Gfx12Gemm:
    m: int
    n: int
    k: int
    dtype: str = "bf16"
    scale: str = "none"
    out_dtype: str = "fp32"

    def __post_init__(self):
        if self.dtype not in ("bf16", "fp8"):
            raise ValueError("expected bf16 or OCP fp8")
        if self.scale not in ("none", "tensor", "row", "a_row", "b_channel") or (self.dtype == "bf16" and self.scale != "none"):
            raise ValueError("FP8 scale must be none, tensor, or row")
        if self.out_dtype not in ("fp32", "bf16") or self.dtype == self.out_dtype == "bf16":
            raise ValueError("BF16 output is supported for FP8 inputs")
        if min(self.m, self.n, self.k) <= 0:
            raise ValueError("M, N and K must be positive")
        if self.n % self.block_n or self.k % 16 or (not self.runtime_m and self.m % self.block_m):
            raise ValueError("matrix dimensions must align with the selected GEMM tile")
        if max(self.m * self.k * 2, self.n * self.k * 2, self.m * self.n * 4) >= 2**32:
            raise ValueError("matrix exceeds 32-bit byte indexing")

    @property
    def runtime_m(self) -> bool:
        return self.dtype == "fp8" and self.n % 64 == self.k % 64 == 0

    @property
    def cooperative_tile(self) -> tuple[int, int, int] | None:
        if self.dtype == "fp8":
            if self.runtime_m:
                if self.n % 128 == 0:
                    return 128, 128, 128 if self.single_lds else 64
                return 64, 64, 64
            return None
        if (self.m < 64 or self.k < 64
                or self.m % 64 or self.n % 64 or self.k % 32):
            return None
        if self.single_lds:
            return 128, 96, 64
        if self.m >= 1024 and self.m % 128 == 0 and self.n % 128 == 0:
            return 128, 128, 32
        if self.m >= 256 and self.m % 128 == 0:
            depth = 64 if self.m >= 1024 and self.k % 64 == 0 else 32
            return 128, 64, depth
        return 64, 64, 32

    @property
    def single_lds(self) -> bool:
        if self.dtype == "fp8":
            return self.runtime_m and self.n % 128 == self.k % 128 == 0
        # These projection shapes benefit from the wider N tile and lower LDS allocation.
        return self.dtype == "bf16" and (self.m, self.n, self.k) in (
            (512, 4608, 3584), (2048, 4608, 3584),
        )

    @property
    def fp8_group_m(self):
        return 4 if self.single_lds else 1

    @property
    def row_scale(self):
        return self.scale in ("row", "a_row")

    @property
    def channel_scale(self):
        return self.scale in ("row", "b_channel")

    @property
    def block_m(self):
        if (tile := self.cooperative_tile) is not None:
            return tile[0]
        return 16 if self.m == 16 else 32

    @property
    def block_n(self):
        if (tile := self.cooperative_tile) is not None:
            return tile[1]
        return 128 if self.m == 16 else 64

    @property
    def name(self):
        rows = "mx" if self.runtime_m else f"{self.m}x"
        return f"gfx12_gemm_{self.dtype}_{rows}{self.n}x{self.k}_{self.scale}" + ("_bf16out" if self.out_dtype == "bf16" else "")

    @property
    def grid(self):
        return self.n // self.block_n, (self.m + self.block_m - 1) // self.block_m, 1

    block = (128, 1, 1)

    def emit(self, target: TargetSpec = GFX1201):
        """Return the instructions and metadata for this GEMM."""
        if target.isa_dialect != "gfx12":
            raise ValueError("gfx12 GEMM requires a gfx12 target")
        c = GpuContext(target)
        pointers = ("a", "b", "d", "a_scale", "b_scale")
        args = [FunctionArgument("global_buffer", name, None, 8) for name in pointers]
        if self.runtime_m:
            args.extend(FunctionArgument("by_value", name, None, 4)
                        for name in ("m_runtime", "reserved"))
        else:
            args.append(FunctionArgument("global_buffer", "reserved", None, 8))
        meta = FunctionMeta(self.name, args, target)
        meta.workgroup_size = self.block[0]
        meta.workgroup_id_dims = 2
        if (tile := self.cooperative_tile) is not None:
            if self.dtype == "fp8":
                from generator.gfx12_gemm_fp8 import emit_cooperative_fp8

                emit_cooperative_fp8(c, meta, self, tile)
            else:
                from generator.gfx12_gemm_bf16 import emit_cooperative_bf16

                emit_cooperative_bf16(c, meta, self, tile)
            return c, meta

        elt = 1 if self.dtype == "fp8" else 2
        words = 2 * elt
        read = c.ds_load_b64 if elt == 1 else c.ds_load_b128
        write = c.ds_store_b64 if elt == 1 else c.ds_store_b128
        load_half = c.global_load_b32 if elt == 1 else c.global_load_b64
        mma = c.v_wmma_f32_16x16x16_fp8_fp8 if elt == 1 else c.v_wmma_f32_16x16x16_bf16

        slot_bytes = 8192
        meta.group_segment_fixed_size = 2 * slot_bytes

        kernarg = SgprRange(0, 2)
        a_ptr, b_ptr, d_ptr = (SgprRange(i, 2) for i in (8, 10, 12))
        c.s_load_b128(SgprRange(8, 4), kernarg)
        c.s_load_b128(SgprRange(12, 4), kernarg, 16)
        bx, by, step = Sgpr(2), Sgpr(3), Sgpr(4)
        c.s_mov_b32(bx, WorkgroupId.X)
        c.s_mov_b32(by, WorkgroupId.Y)
        c.s_mul_i32(bx, bx, self.block_n)
        c.s_mul_i32(by, by, self.block_m)

        tid, lane, group, row, col = (Vgpr(i) for i in range(5))
        a_addr, b_addr, lds, out_row, tmp = (Vgpr(i) for i in range(5, 10))
        c.v_and_b32(lane, 15, tid)
        c.v_and_b32(group, 16, tid)
        c.v_lshrrev_b32(group, 4, group)
        if self.block_m == 32:
            c.v_and_b32(row, 64, tid)
            c.v_lshrrev_b32(row, 2, row)
            c.v_and_b32(col, 32, tid)
        else:
            c.v_mov_b32(row, 0)
            c.v_and_b32(col, 96, tid)
        c.v_add_u32(row, by, row)
        c.v_lshlrev_b32(tmp, 3, group)
        c.v_add_u32(out_row, row, tmp)
        c.v_add_u32(row, lane, row)
        c.v_add_u32(col, bx, col)
        c.v_add_u32(col, lane, col)

        c.v_mul_lo_u32(a_addr, row, self.k * elt)
        c.v_mul_lo_u32(b_addr, col, self.k * elt)
        c.v_lshlrev_b32(tmp, 2 if elt == 1 else 3, group)
        c.v_add_u32(a_addr, tmp, a_addr)
        c.v_add_u32(b_addr, tmp, b_addr)
        # One 16-byte padded slot per thread and operand. Each wave consumes
        # its own fragment, so DScnt suffices without a workgroup barrier.
        c.v_lshlrev_b32(lds, 4, tid)
        lds_offsets = (0, 2048, 4096)
        staging = [VgprRange(i, words) for i in (12, 16, 20)]
        operands = [VgprRange(i, words) for i in (24, 28, 32)]
        acc = [VgprRange(i, 8) for i in (36, 44)]
        for reg in chain.from_iterable(fragment.split() for fragment in acc):
            c.v_mov_b32(reg, 0)

        def prefetch():
            for dst, addr, ptr, offset in zip(
                staging, (a_addr, b_addr, b_addr), (a_ptr, b_ptr, b_ptr), (0, 0, 16 * self.k * elt)
            ):
                low, high = dst.split(elt)
                load_half(low, addr, offset, ptr)
                load_half(high, addr, offset + 8 * elt, ptr)

        def spill():
            c.s_wait_loadcnt(0)
            for buffer, offset in zip(staging, lds_offsets):
                write(lds, buffer, offset)

        def load_lds():
            c.s_wait_dscnt(0)
            for buffer, offset in zip(operands, lds_offsets):
                read(buffer, lds, offset)

        def compute():
            c.s_wait_dscnt(0)
            mma(acc[0], operands[0], operands[1], acc[0])
            mma(acc[1], operands[0], operands[2], acc[1])

        c.s_wait_kmcnt(0)
        prefetch()
        spill()
        if self.k > 16:
            c.s_mov_b32(step, 1)
            c.label(f"{self.name}_prefetch")
            c.v_add_u32(a_addr, 16 * elt, a_addr)
            c.v_add_u32(b_addr, 16 * elt, b_addr)
            prefetch()
            load_lds()
            c.v_xor_b32(lds, slot_bytes, lds)
            # Commit the next global tile to the alternate LDS buffer after
            # issuing the previous tile's matrix instructions.
            compute()
            spill()
            c.s_add_i32(step, step, 1)
            c.s_cmp_lt_u32(step, self.k // 16)
            c.s_cbranch_scc1(f"{self.name}_prefetch")
        load_lds()
        compute()

        out_addr = Vgpr(52)
        if self.dtype == "fp8":
            from generator.gfx12_gemm_fp8 import emit_fp8_epilogue

            next_reg = 53

            def reserve(size=1):
                nonlocal next_reg
                index = next_reg
                next_reg += size
                return Vgpr(index) if size == 1 else VgprRange(index, size)

            emit_fp8_epilogue(c, self, reserve, [acc], out_row, col, out_addr, d_ptr)
            return c, meta

        c.v_lshlrev_b32(col, 2, col)
        c.v_mul_lo_u32(out_addr, out_row, self.n * 4)
        c.v_add_u32(out_addr, col, out_addr)
        for i, (x, y) in enumerate(zip(acc[0].split(), acc[1].split())):
            c.global_store_b32(out_addr, x, i * self.n * 4, d_ptr)
            c.global_store_b32(out_addr, y, i * self.n * 4 + 64, d_ptr)
        c.s_wait_storecnt(0)
        c.s_endpgm()
        return c, meta

    def assembly(self, target: TargetSpec = GFX1201):
        kernel = replace(self, m=1) if self.runtime_m and self.m != 1 else self
        return kernel._assembly(target)

    @lru_cache(maxsize=128)
    def _assembly(self, target: TargetSpec):
        return generate_kernel_assembly(*self.emit(target))
