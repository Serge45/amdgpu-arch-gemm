import math
import struct
from typing import List, Callable, Literal
import numpy as np
from generator.generator import (
    Vgpr,
    VgprRange,
    Sgpr,
    SgprRange,
    AccVgpr,
    AccVgprRange,
    GpuContext,
)
from generator.target_spec import TargetSpec
from generator.isa import WorkgroupId


class GeneralMemoryModel:
    hw = "Mock"

    def __init__(self, num_bytes: int):
        self.num_bytes: int = num_bytes
        self.inst_fifo: List[Callable] = []
        self.mem = bytearray(num_bytes)

    def __len__(self):
        return len(self.mem)

    def waitcnt(self, lgkmcnt: int):
        assert lgkmcnt >= 0
        print(f"{self.hw} waitcnt {lgkmcnt}")
        num_insts = len(self.inst_fifo)
        if lgkmcnt == 0:
            for i in self.inst_fifo:
                i()
            self.inst_fifo.clear()
        else:
            inst_to_run = self.inst_fifo[: num_insts - lgkmcnt]
            self.inst_fifo = self.inst_fifo[num_insts - lgkmcnt :]
            for i in inst_to_run:
                i()


class LocalDataShare(GeneralMemoryModel):
    hw = "LDS"


class ScalarMemory(GeneralMemoryModel):
    hw = "SMEM"


class VectorMemory(GeneralMemoryModel):
    hw = "VMEM"


class GcnVirtualMachine:
    def __init__(
        self, num_total_sgpr: int, num_total_vgpr: int, wavefront_size: int,
        *, target: TargetSpec | None = None,
    ):
        self.wavefront_size = wavefront_size
        self.target = target
        self.workgroup_id = (0, 0)
        self.s = [0] * num_total_sgpr
        self.v = [[0] * wavefront_size for _ in range(num_total_vgpr)]
        self.a = [[0] * wavefront_size for _ in range(num_total_vgpr)]
        self.scc = 0
        self.vcc = [0] * num_total_vgpr
        self.exec_mask = (1 << wavefront_size) - 1
        self.pc = 0
        self.pc_end = 0
        self.labels = {}
        self.smem = ScalarMemory(1024)
        self.vmem = VectorMemory(65536)
        self.lds = LocalDataShare(65536)
        self._global_loads: list[tuple[set[int], Callable]] = []
        self._global_stores: list[tuple[set[int], Callable]] = []
        self._workgroup_barrier_signaled = False

    def _accumulate_labels(self, context: GpuContext):
        self.label = {}

        for line_no, inst in enumerate(context.instructions):
            inst_str: str = inst[0]().split(" ")[0]
            if inst_str.endswith(":"):
                self.labels[inst_str[:-1]] = line_no

    def run(self, context: GpuContext):
        for _ in self._run_to_barriers(context):
            pass

    @staticmethod
    def run_workgroup(context: GpuContext, waves: list["GcnVirtualMachine"]):
        """Run waves with shared memory contents and per-wave wait queues."""
        for wave in waves[1:]:
            wave.lds.mem = waves[0].lds.mem
            wave.vmem.mem = waves[0].vmem.mem
        runners = [wave._run_to_barriers(context) for wave in waves]
        while runners:
            states = [next(runner, None) for runner in runners]
            if all(state is None for state in states):
                return
            if any(state != states[0] for state in states):
                raise RuntimeError("waves diverged at a workgroup barrier")

    def _run_to_barriers(self, context: GpuContext):
        self._accumulate_labels(context)
        self.pc = 0
        self.pc_end = len(context.instructions)

        while self.pc < self.pc_end:
            inst = context.instructions[self.pc]
            inst_str: str = inst[0]().split(" ")[0]
            args = inst[1:]
            if hasattr(self, inst_str):
                print(f"inst: {inst[0]()}")
                f = getattr(self, inst_str)
                f(*args)
            elif inst_str.endswith(":"):
                print(f"label: {inst_str}")
            elif inst_str.startswith("//"):
                print(f"comment: {inst_str}")
            else:
                print(f"Unsupported instruction: {inst_str}")
            self.pc += 1
            if inst_str == "s_barrier_wait":
                yield self.pc

    def s_mov_b32(self, dst: Sgpr | Literal["exec_lo"], src: Sgpr | int | float):
        if dst == "exec_lo":
            self.exec_mask = self._get_s_inst_src_val(src) & 0xFFFFFFFF
            return
        if isinstance(src, WorkgroupId):
            val = self.workgroup_id[0 if src is WorkgroupId.X else 1]
        else:
            val = src if isinstance(src, int) else self.s[src.index]
        self.s[dst.index] = val

    def s_mov_b64(self, dst: SgprRange, src: SgprRange):
        assert dst.size == src.size

        for i in range(dst.size):
            self.s[dst.index + i] = self.s[src.index + i]

    def s_lshl_b32(self, dst: Sgpr, src: Sgpr, shift: int | Sgpr):
        val = shift if isinstance(shift, int) else self.s[shift.index]
        self.s[dst.index] = self.s[src.index] << val

    def s_lshr_b32(self, dst: Sgpr, src: Sgpr, shift: int | Sgpr):
        val = shift if isinstance(shift, int) else self.s[shift.index]
        self.s[dst.index] = self.s[src.index] >> val

    def s_mul_i32(self, dst: Sgpr, src0: int | Sgpr, src1: int | Sgpr):
        val0 = src0 if isinstance(src0, int) else self.s[src0.index]
        val1 = src1 if isinstance(src1, int) else self.s[src1.index]
        self.s[dst.index] = val0 * val1

    def s_mul_hi_u32(self, dst: Sgpr, src0: int | Sgpr, src1: int | Sgpr):
        val0 = (src0 if isinstance(src0, int) else self.s[src0.index]) & 0xFFFFFFFF
        val1 = (src1 if isinstance(src1, int) else self.s[src1.index]) & 0xFFFFFFFF
        self.s[dst.index] = ((val0 * val1) >> 32) & 0xFFFFFFFF

    def s_add_i32(self, dst: Sgpr, src0: int | Sgpr, src1: int | Sgpr):
        val0 = src0 if isinstance(src0, int) else self.s[src0.index]
        val1 = src1 if isinstance(src1, int) else self.s[src1.index]
        self.s[dst.index] = val0 + val1

    def s_add_u32(self, dst: Sgpr, src0: int | Sgpr, src1: int | Sgpr):
        val0 = (src0 if isinstance(src0, int) else self.s[src0.index]) & 0xFFFFFFFF
        val1 = (src1 if isinstance(src1, int) else self.s[src1.index]) & 0xFFFFFFFF
        total = val0 + val1
        self.s[dst.index] = total & 0xFFFFFFFF
        self.scc = int(total > 0xFFFFFFFF)

    def s_addc_u32(self, dst: Sgpr, src0: int | Sgpr, src1: int | Sgpr):
        val0 = (src0 if isinstance(src0, int) else self.s[src0.index]) & 0xFFFFFFFF
        val1 = (src1 if isinstance(src1, int) else self.s[src1.index]) & 0xFFFFFFFF
        total = val0 + val1 + self.scc
        self.s[dst.index] = total & 0xFFFFFFFF
        self.scc = int(total > 0xFFFFFFFF)

    def s_sub_i32(self, dst: Sgpr, src0: int | Sgpr, src1: int | Sgpr):
        val0 = src0 if isinstance(src0, int) else self.s[src0.index]
        val1 = src1 if isinstance(src1, int) else self.s[src1.index]
        self.s[dst.index] = val0 - val1

    def s_and_b32(self, dst: Sgpr, src0: int | Sgpr, src1: int | Sgpr):
        val0 = src0 if isinstance(src0, int) else self.s[src0.index]
        val1 = src1 if isinstance(src1, int) else self.s[src1.index]
        self.s[dst.index] = val0 & val1

    def s_cmp_lt_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        val_lhs = lhs if isinstance(lhs, int) else self.s[lhs.index]
        val_rhs = rhs if isinstance(rhs, int) else self.s[rhs.index]
        self.scc = int(val_lhs < val_rhs)

    def s_cmp_le_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        val_lhs = lhs if isinstance(lhs, int) else self.s[lhs.index]
        val_rhs = rhs if isinstance(rhs, int) else self.s[rhs.index]
        self.scc = int(val_lhs <= val_rhs)

    def s_cmp_eq_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        l = self._get_s_inst_src_val(lhs)
        r = self._get_s_inst_src_val(rhs)
        self.scc = int(l == r)

    def s_cmp_ge_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        l = self._get_s_inst_src_val(lhs)
        r = self._get_s_inst_src_val(rhs)
        self.scc = int(l >= r)

    def s_cmp_gt_u32(self, lhs: Sgpr | int, rhs: Sgpr | int):
        l = self._get_s_inst_src_val(lhs)
        r = self._get_s_inst_src_val(rhs)
        self.scc = int(l > r)

    def s_cselect_b32(self, dst: Sgpr, lhs: Sgpr | int, rhs: Sgpr | int):
        val_lhs = lhs if isinstance(lhs, int) else self.s[lhs.index]
        val_rhs = rhs if isinstance(rhs, int) else self.s[rhs.index]

        if self.scc:
            self.s[dst.index] = val_lhs
        else:
            self.s[dst.index] = val_rhs

    def s_cbranch_scc1(self, name: str):
        if self.scc:
            next_pc = self.labels[GpuContext.get_label_name(name)]
            self.pc = next_pc

    def s_cbranch_scc0(self, name: str):
        if not self.scc:
            next_pc = self.labels[GpuContext.get_label_name(name)]
            self.pc = next_pc

    def s_cbranch_vccz(self, name: str):
        if not any(self.vcc):
            next_pc = self.labels[GpuContext.get_label_name(name)]
            self.pc = next_pc

    def s_branch(self, name: str):
        next_pc = self.labels[GpuContext.get_label_name(name)]
        self.pc = next_pc

    def s_barrier(self):
        pass

    def s_setprio(self, prio: int):
        pass

    def s_nop(self, imm: int = 0):
        pass

    def s_waitcnt(self, vmcnt: int = None, lgkmcnt: int = None):
        if lgkmcnt is not None:
            lgkmcnt = min(lgkmcnt, 15)
            if lgkmcnt > 0:
                self.lds.waitcnt(lgkmcnt)
                lds_remain = len(self.lds.inst_fifo)
                if lds_remain < lgkmcnt:
                    self.smem.waitcnt(lgkmcnt - lds_remain)
            else:
                self.lds.waitcnt(0)
                self.smem.waitcnt(0)

    def s_wait_loadcnt(self, count: int):
        self._wait_global(self._global_loads, count)

    def s_wait_dscnt(self, count: int):
        self.lds.waitcnt(min(count, len(self.lds.inst_fifo)))

    def s_wait_storecnt(self, count: int):
        self._wait_global(self._global_stores, count)

    @staticmethod
    def _wait_global(queue, count: int):
        assert count >= 0
        completed = max(0, len(queue) - count)
        for _, operation in queue[:completed]:
            operation()
        del queue[:completed]

    def s_wait_samplecnt(self, count: int):
        # The VM does not issue image samples.
        assert count >= 0

    def s_wait_kmcnt(self, count: int):
        self.smem.waitcnt(min(count, len(self.smem.inst_fifo)))

    def s_barrier_signal(self):
        # This VM executes one wave, which is the barrier's sole participant.
        self._workgroup_barrier_signaled = True

    def s_barrier_wait(self):
        if not self._workgroup_barrier_signaled:
            raise RuntimeError("Workgroup barrier wait requires a prior signal")
        self._workgroup_barrier_signaled = False

    def s_memrealtime(self, dst: SgprRange):
        assert dst.size == 2
        s0, s1 = dst.split()
        self.s[s0.index] = self.pc & 0xFFFFFFFF
        self.s[s1.index] = (self.pc >> 32) & 0xFFFFFFFF

    def s_endpgm(self):
        assert len(self.lds.inst_fifo) == 0
        if self._global_stores:
            self.s_wait_storecnt(0)
        self.pc = self.pc_end

    def v_mov_b32(self, dst: Vgpr, src: Sgpr | Vgpr | int | float):
        if not isinstance(src, Vgpr):
            val = self.s[src.index] if isinstance(src, Sgpr) else src
            if isinstance(src, float):
                val = int.from_bytes(struct.pack("f", src), "little")
            for i in range(self.wavefront_size):
                self.v[dst.index][i] = val
        else:
            self.v[dst.index] = self.v[src.index][:]

    def _get_s_inst_src_val(self, src: Sgpr | int) -> int:
        if isinstance(src, Sgpr):
            return self.s[src.index]
        return int(src)

    def _get_v_inst_src_val(self, src: Vgpr | Sgpr | AccVgpr | VgprRange | int | float):
        if not isinstance(src, (Vgpr, AccVgpr, VgprRange)):
            val = self.s[src.index] if isinstance(src, Sgpr) else src
            if isinstance(src, float):
                val = int.from_bytes(struct.pack("f", src), "little")
            return [val] * self.wavefront_size
        elif isinstance(src, AccVgpr):
            return self.a[src.index][:]
        elif isinstance(src, VgprRange):
            return self.v[src.index][:]
        else:
            return self.v[src.index][:]

    def v_and_b32(
        self, dst: Vgpr, src0: Vgpr | int | float, src1: Sgpr | Vgpr | int | float
    ):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = val0[i] & val1[i]

    def v_or_b32(
        self, dst: Vgpr, src0: Vgpr | int | float, src1: Sgpr | Vgpr | int | float
    ):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = (val0[i] | val1[i]) & 0xFFFFFFFF

    def v_cmp_gt_u32(self, src0: Sgpr | Vgpr | int, vsrc1: Vgpr):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(vsrc1)
        for i in range(self.wavefront_size):
            self.vcc[i] = int((val0[i] & 0xFFFFFFFF) > (val1[i] & 0xFFFFFFFF))

    def v_cmpx_gt_u32(self, limit: Sgpr, row: Vgpr):
        bound = self.s[limit.index] & 0xFFFFFFFF
        self.exec_mask &= sum(1 << lane for lane, value in enumerate(self.v[row.index])
                              if (value & 0xFFFFFFFF) < bound)

    def v_cmp_gt_f32(self, src0: Sgpr | Vgpr | int | float, vsrc1: Vgpr):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(vsrc1)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            f1 = GcnVirtualMachine.gpr_val_to_float(val1[i])
            self.vcc[i] = int((not math.isnan(f0)) and (not math.isnan(f1)) and (f0 > f1))

    def v_cmp_lt_u32(self, src0: Sgpr | Vgpr | int, vsrc1: Vgpr):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(vsrc1)
        for i in range(self.wavefront_size):
            self.vcc[i] = int((val0[i] & 0xFFFFFFFF) < (val1[i] & 0xFFFFFFFF))

    def v_cndmask_b32(self, dst: Vgpr, src0: Sgpr | Vgpr | int, vsrc1: Vgpr):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(vsrc1)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = val1[i] if self.vcc[i] else val0[i]

    def v_add_u32(self, dst: Vgpr, src0: Vgpr | int, src1: Sgpr | Vgpr | int):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = val0[i] + val1[i]

    def v_add_i32(self, dst: Vgpr, src0: Vgpr | int, src1: Sgpr | Vgpr | int):
        self.v_add_u32(dst, src0, src1)

    def v_lshlrev_b32(
        self, dst: Vgpr, shift: Vgpr | int | float, src: Sgpr | Vgpr | int | float
    ):
        shift_val, val = self._get_v_inst_src_val(shift), self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = (val[i] << (shift_val[i] & 0x1F)) & 0xFFFFFFFF

    def v_lshrrev_b32(
        self, dst: Vgpr, shift: Vgpr | int | float, src: Sgpr | Vgpr | int | float
    ):
        shift_val, val = self._get_v_inst_src_val(shift), self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = val[i] >> shift_val[i]

    def v_mul_lo_u32(self, dst: Vgpr, src0: Vgpr | int, src1: Sgpr | Vgpr | int):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = val0[i] * val1[i]

    def v_xor_b32(self, dst: Vgpr, src0: Vgpr | Sgpr | int, src1: Sgpr | Vgpr | int):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = (val0[i] ^ val1[i]) & 0xFFFFFFFF

    @staticmethod
    def float_to_gpr_val(f: float) -> int:
        return int.from_bytes(struct.pack("f", f), "little")

    @staticmethod
    def gpr_val_to_float(v: int) -> float:
        return struct.unpack("f", int.to_bytes(v, 4, "little"))[0]

    def v_mul_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        val0, val1 = [
            GcnVirtualMachine.gpr_val_to_float(val0[i])
            for i in range(self.wavefront_size)
        ], [
            GcnVirtualMachine.gpr_val_to_float(val1[i])
            for i in range(self.wavefront_size)
        ]
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(val0[i] * val1[i])

    def v_add_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            f1 = GcnVirtualMachine.gpr_val_to_float(val1[i])
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(f0 + f1)

    def v_sub_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            f1 = GcnVirtualMachine.gpr_val_to_float(val1[i])
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(f0 - f1)

    def v_max_f32(self, dst: Vgpr, src0: Vgpr | Sgpr | float, src1: Sgpr | Vgpr | float):
        val0, val1 = self._get_v_inst_src_val(src0), self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            f1 = GcnVirtualMachine.gpr_val_to_float(val1[i])
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(max(f0, f1))

    def v_exp_f32(self, dst: Vgpr, src: Vgpr | Sgpr | float):
        val0 = self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            res = 0.0 if f0 < -126.0 else (float("inf") if f0 > 128.0 else (2.0 ** f0))
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(res)

    def v_rcp_f32(self, dst: Vgpr, src: Vgpr | Sgpr | float):
        val0 = self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            res = float("inf") if f0 == 0.0 else (1.0 / f0)
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(res)

    def v_cvt_pkrtz_f16_f32(self, dst: Vgpr, src0: Vgpr, src1: Vgpr):
        val0 = self._get_v_inst_src_val(src0)
        val1 = self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            f1 = GcnVirtualMachine.gpr_val_to_float(val1[i])
            h0 = int(np.float16(f0).view(np.uint16))
            h1 = int(np.float16(f1).view(np.uint16))
            self.v[dst.index][i] = (h0 & 0xFFFF) | ((h1 & 0xFFFF) << 16)

    def v_cvt_pk_fp8_f32(self, dst: Vgpr, src0: Vgpr, src1: Vgpr, word_sel: int = 0):
        val0 = self._get_v_inst_src_val(src0)
        val1 = self._get_v_inst_src_val(src1)
        for i in range(self.wavefront_size):
            f0 = GcnVirtualMachine.gpr_val_to_float(val0[i])
            f1 = GcnVirtualMachine.gpr_val_to_float(val1[i])
            b0 = self._pack_fp8_e4m3_fnuz(f0)
            b1 = self._pack_fp8_e4m3_fnuz(f1)
            packed16 = ((b1 & 0xFF) << 8) | (b0 & 0xFF)
            cur = self.v[dst.index][i] & 0xFFFFFFFF
            if word_sel:
                self.v[dst.index][i] = (cur & 0x0000FFFF) | (packed16 << 16)
            else:
                self.v[dst.index][i] = (cur & 0xFFFF0000) | packed16

    def v_cvt_pk_f32_fp8_sdwa(self, dst: VgprRange, src: Vgpr, word_sel: int = 1):
        self.v_cvt_pk_f32_fp8(dst, src, word_sel=word_sel)

    def v_cvt_pk_f32_fp8(self, dst: VgprRange, src: Vgpr, word_sel: int = 0):
        val = self._get_v_inst_src_val(src)
        shift = 16 if word_sel else 0
        for i in range(self.wavefront_size):
            b0 = (val[i] >> shift) & 0xFF
            b1 = (val[i] >> (shift + 8)) & 0xFF
            f0 = self._unpack_fp8_e4m3_fnuz(b0)
            f1 = self._unpack_fp8_e4m3_fnuz(b1)
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(f0)
            self.v[dst.index + 1][i] = GcnVirtualMachine.float_to_gpr_val(f1)

    def v_cvt_f32_f16(self, dst: Vgpr, src: Vgpr):
        val0 = self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            f0 = self._unpack_fp16(val0[i] & 0xFFFF)
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(f0)

    def v_cvt_f32_i32(self, dst: Vgpr, src: Vgpr):
        val0 = self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            u = val0[i] & 0xFFFFFFFF
            s_val = u - 0x100000000 if (u & 0x80000000) else u
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(float(s_val))

    def v_fma_f32(
        self,
        dst: Vgpr,
        src0: Vgpr | float,
        src1: Sgpr | Vgpr | float,
        src2: Sgpr | Vgpr | float,
    ):
        a, b, c = (
            self._get_v_inst_src_val(src0),
            self._get_v_inst_src_val(src1),
            self._get_v_inst_src_val(src2),
        )
        a = [GcnVirtualMachine.gpr_val_to_float(i) for i in a]
        b = [GcnVirtualMachine.gpr_val_to_float(i) for i in b]
        c = [GcnVirtualMachine.gpr_val_to_float(i) for i in c]
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = GcnVirtualMachine.float_to_gpr_val(
                a[i] * b[i] + c[i]
            )

    def v_perm_b32(
        self,
        dst: Vgpr,
        src0: Vgpr | int,
        src1: Vgpr | int,
        src2: Sgpr | Vgpr | int,
    ):
        val0 = self._get_v_inst_src_val(src0)
        val1 = self._get_v_inst_src_val(src1)
        val2 = self._get_v_inst_src_val(src2)
        for i in range(self.wavefront_size):
            b1 = int.to_bytes(val1[i] & 0xFFFFFFFF, 4, "little")
            b0 = int.to_bytes(val0[i] & 0xFFFFFFFF, 4, "little")
            src_bytes = b1 + b0
            sel = int.to_bytes(val2[i] & 0xFFFFFFFF, 4, "little")
            out_bytes = bytearray(4)
            for byte_idx in range(4):
                ctrl = sel[byte_idx] & 0x1F
                if ctrl < 8:
                    out_bytes[byte_idx] = src_bytes[ctrl]
                elif ctrl == 0x0C:
                    out_bytes[byte_idx] = 0
                elif ctrl == 0x0D:
                    out_bytes[byte_idx] = 0xFF
                elif ctrl == 0x0E:
                    out_bytes[byte_idx] = 0xFF if (src_bytes[7] & 0x80) else 0
                elif ctrl == 0x0F:
                    out_bytes[byte_idx] = 0xFF if (src_bytes[3] & 0x80) else 0
                else:
                    out_bytes[byte_idx] = 0
            self.v[dst.index][i] = int.from_bytes(out_bytes, "little")

    def v_mov_b64(self, dst: VgprRange, src: VgprRange | int | float):
        pass

    def v_accvgpr_write_b32(self, dst: AccVgpr, src: int | Vgpr):
        val = self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            self.a[dst.index][i] = val[i]

    def v_accvgpr_read_b32(self, dst: Vgpr, src: AccVgpr):
        val = self._get_v_inst_src_val(src)
        for i in range(self.wavefront_size):
            self.v[dst.index][i] = val[i]

    def _buffer_load_bytes(
        self,
        dst: Vgpr | VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
        num_elem_bytes: int,
    ):
        assert srd.size == 4
        srd0, srd1, srd2, _ = srd.split()
        base = self.s[srd0.index] | (self.s[srd1.index] << 32)
        voffset_val = self._get_v_inst_src_val(voffset)
        soffset_val = self._get_v_inst_src_val(soffset)
        num_bytes = self._get_v_inst_src_val(srd2)[0]
        dst_idx = dst.index
        for i in range(self.wavefront_size):
            offset = (voffset_val[i] & 0xFFFFFFFF) + soffset_val[i] + const_offset
            if offset + num_elem_bytes <= num_bytes:
                addr = base + offset
                self.v[dst_idx][i] = int.from_bytes(
                    self.vmem.mem[addr : addr + num_elem_bytes], "little"
                )
            else:
                self.v[dst_idx][i] = 0

    def buffer_load_dword(
        self,
        dst: Vgpr | VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self._buffer_load_bytes(dst, voffset, srd, soffset, const_offset, 4)

    def buffer_load_ushort(
        self,
        dst: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self._buffer_load_bytes(dst, voffset, srd, soffset, const_offset, 2)

    def buffer_load_ubyte(
        self,
        dst: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self._buffer_load_bytes(dst, voffset, srd, soffset, const_offset, 1)

    def buffer_load_dwordx2(
        self,
        dst: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        dst0, dst1 = dst.split()
        self.buffer_load_dword(dst0, voffset, srd, soffset, const_offset)
        self.buffer_load_dword(dst1, voffset, srd, soffset, const_offset + 4)

    def buffer_load_dwordx4(
        self,
        dst: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        dst0, dst1 = dst.split(num_comp=2)
        self.buffer_load_dwordx2(dst0, voffset, srd, soffset, const_offset)
        self.buffer_load_dwordx2(dst1, voffset, srd, soffset, const_offset + 8)

    def _buffer_store_bytes(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
        num_elem_bytes: int,
    ):
        assert srd.size == 4
        srd0, srd1, srd2, _ = srd.split()
        base = self.s[srd0.index] | (self.s[srd1.index] << 32)
        val = self._get_v_inst_src_val(data)
        voffset_val = self._get_v_inst_src_val(voffset)
        soffset_val = self._get_v_inst_src_val(soffset)
        num_bytes = self._get_v_inst_src_val(srd2)[0]
        mask = (1 << (8 * num_elem_bytes)) - 1
        for i in range(self.wavefront_size):
            offset = (voffset_val[i] & 0xFFFFFFFF) + soffset_val[i] + const_offset
            if offset + num_elem_bytes <= num_bytes:
                addr = base + offset
                self.vmem.mem[addr : addr + num_elem_bytes] = int.to_bytes(
                    val[i] & mask, num_elem_bytes, "little"
                )

    def buffer_store_dword(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self._buffer_store_bytes(data, voffset, srd, soffset, const_offset, 4)

    def buffer_store_short(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self._buffer_store_bytes(data, voffset, srd, soffset, const_offset, 2)

    def buffer_store_byte(
        self,
        data: Vgpr,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        self._buffer_store_bytes(data, voffset, srd, soffset, const_offset, 1)

    def buffer_store_dwordx2(
        self,
        data: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        dst0, dst1 = data.split()
        self.buffer_store_dword(dst0, voffset, srd, soffset, const_offset)
        self.buffer_store_dword(dst1, voffset, srd, soffset, const_offset + 4)

    def buffer_store_dwordx4(
        self,
        data: VgprRange,
        voffset: Vgpr,
        srd: SgprRange,
        soffset: Sgpr | int,
        const_offset: int,
    ):
        dst0, dst1 = data.split(2)
        self.buffer_store_dwordx2(dst0, voffset, srd, soffset, const_offset)
        self.buffer_store_dwordx2(dst1, voffset, srd, soffset, const_offset + 8)

    def _global_memory(self, addr, data, const_offset, sbase, *, store, word_bytes=4):
        regs = data.split() if isinstance(data, VgprRange) else [data]
        if sbase is None:
            lo, hi = addr.split()
            addresses = [
                ((low & 0xFFFFFFFF) | ((high & 0xFFFFFFFF) << 32)) + const_offset
                for low, high in zip(self.v[lo.index], self.v[hi.index])
            ]
        else:
            lo, hi = sbase.split()
            base = (self.s[lo.index] & 0xFFFFFFFF) | ((self.s[hi.index] & 0xFFFFFFFF) << 32)
            addresses = [base + (index & 0xFFFFFFFF) + const_offset for index in self.v[addr.index]]

        lanes = [lane for lane in range(self.wavefront_size) if self.exec_mask & (1 << lane)]
        addresses = [addresses[lane] for lane in lanes]
        end = word_bytes * len(regs)
        if any(address < 0 or address + end > len(self.vmem) for address in addresses):
            raise IndexError("gfx12 global memory access out of bounds")
        words = {address + offset for address in addresses for offset in range(0, end, 2)}
        previous = self._global_loads if store else self._global_stores
        # The two counters are independent, but accesses to the same address
        # from this wave are ordered. Complete older overlapping operations.
        for index in range(len(previous) - 1, -1, -1):
            if words & previous[index][0]:
                self._wait_global(previous, len(previous) - index - 1)
                break

        if store:
            values = [[self.v[reg.index][lane] for lane in lanes] for reg in regs]

            def complete():
                for word, lanes in enumerate(values):
                    for address, value in zip(addresses, lanes):
                        offset = address + word_bytes * word
                        width = "<I" if word_bytes == 4 else "<H"
                        struct.pack_into(width, self.vmem.mem, offset, value & ((1 << (word_bytes * 8)) - 1))

            self._global_stores.append((words, complete))
        else:
            def complete():
                for word, reg in enumerate(regs):
                    for lane, address in zip(lanes, addresses):
                        self.v[reg.index][lane] = struct.unpack_from(
                            "<I", self.vmem.mem, address + 4 * word)[0]

            self._global_loads.append((words, complete))

    def global_load_b32(self, dst, addr, const_offset=0, sbase=None):
        self._global_memory(addr, dst, const_offset, sbase, store=False)

    def global_load_b64(self, dst, addr, const_offset=0, sbase=None):
        self._global_memory(addr, dst, const_offset, sbase, store=False)

    def global_load_b128(self, dst, addr, const_offset=0, sbase=None):
        self._global_memory(addr, dst, const_offset, sbase, store=False)

    def v_swap_b32(self, first, second):
        self.v[first.index], self.v[second.index] = self.v[second.index], self.v[first.index]

    def global_store_b16(self, addr, data, const_offset=0, sbase=None):
        self._global_memory(addr, data, const_offset, sbase, store=True, word_bytes=2)

    def global_store_b32(self, addr, data, const_offset=0, sbase=None):
        self._global_memory(addr, data, const_offset, sbase, store=True)

    def global_store_b64(self, addr, data, const_offset=0, sbase=None):
        self._global_memory(addr, data, const_offset, sbase, store=True)

    def global_store_b128(self, addr, data, const_offset=0, sbase=None):
        self._global_memory(addr, data, const_offset, sbase, store=True)

    def ds_write_b32(
        self, dst: Vgpr, vdata: Vgpr | List[int], const_offset: int, push_fifo=True
    ):
        val = self._get_v_inst_src_val(vdata) if isinstance(vdata, Vgpr) else vdata
        voffset_val = self._get_v_inst_src_val(dst) if isinstance(dst, Vgpr) else dst

        def impl():
            for i in range(self.wavefront_size):
                addr = voffset_val[i] + const_offset
                self.lds.mem[addr : addr + 4] = int.to_bytes(val[i], 4, "little")

        if push_fifo:
            self.lds.inst_fifo.append(impl)
        else:
            impl()

    def ds_write_b64(self, dst: Vgpr, vdata: VgprRange, const_offset: int):
        d0, d1 = [self._get_v_inst_src_val(i) for i in vdata.split()]
        voffset_val = self._get_v_inst_src_val(dst)

        def impl():
            self.ds_write_b32(voffset_val, d0, const_offset, push_fifo=False)
            self.ds_write_b32(voffset_val, d1, const_offset + 4, push_fifo=False)

        self.lds.inst_fifo.append(impl)

    def ds_write_b128(self, dst: Vgpr, vdata: VgprRange, const_offset: int):
        d0, d1, d2, d3 = [self._get_v_inst_src_val(i) for i in vdata.split()]
        voffset_val = self._get_v_inst_src_val(dst)

        def impl():
            self.ds_write_b32(voffset_val, d0, const_offset, push_fifo=False)
            self.ds_write_b32(voffset_val, d1, const_offset + 4, push_fifo=False)
            self.ds_write_b32(voffset_val, d2, const_offset + 8, push_fifo=False)
            self.ds_write_b32(voffset_val, d3, const_offset + 12, push_fifo=False)

        # FIXME: cause wrong data
        self.lds.inst_fifo.append(impl)

    def ds_read_u16(
        self,
        dst: Vgpr,
        voffset: Vgpr | List[int],
        const_offset: int = 0,
        push_fifo=True,
    ):
        voffset_val = (
            self._get_v_inst_src_val(voffset) if isinstance(voffset, Vgpr) else list(voffset)
        )

        def impl():
            for i in range(self.wavefront_size):
                addr = voffset_val[i] + const_offset
                self.v[dst.index][i] = int.from_bytes(
                    self.lds.mem[addr : addr + 2], "little"
                )

        if push_fifo:
            self.lds.inst_fifo.append(impl)
        else:
            impl()

    def ds_bpermute_b32(
        self,
        dst: Vgpr,
        addr: Vgpr,
        data: Vgpr,
        push_fifo=True,
    ):
        addr_val = list(self._get_v_inst_src_val(addr))
        data_val = list(self._get_v_inst_src_val(data))

        def impl():
            for i in range(self.wavefront_size):
                src_lane = (addr_val[i] >> 2) & (self.wavefront_size - 1)
                self.v[dst.index][i] = data_val[src_lane]

        if push_fifo:
            self.lds.inst_fifo.append(impl)
        else:
            impl()

    def ds_read_b32(
        self,
        dst: Vgpr | List[int],
        voffset: Vgpr | List[int],
        const_offset: int,
        push_fifo=True,
    ):
        voffset_val = (
            self._get_v_inst_src_val(voffset) if isinstance(voffset, Vgpr) else voffset
        )

        def impl():
            for i in range(self.wavefront_size):
                addr = voffset_val[i] + const_offset
                self.v[dst.index][i] = int.from_bytes(
                    self.lds.mem[addr : addr + 4], "little"
                )

        if push_fifo:
            self.lds.inst_fifo.append(impl)
        else:
            impl()

    def ds_read_b64(self, dst: VgprRange, voffset: Vgpr, const_offset: int):
        voffset_val = self._get_v_inst_src_val(voffset)
        d0, d1 = dst.split()

        def impl():
            self.ds_read_b32(d0, voffset_val, const_offset, False)
            self.ds_read_b32(d1, voffset_val, const_offset + 4, False)

        self.lds.inst_fifo.append(impl)

    def ds_read_b128(self, dst: VgprRange, voffset: Vgpr, const_offset: int):
        voffset_val = self._get_v_inst_src_val(voffset)
        d0, d1, d2, d3 = dst.split()

        def impl():
            self.ds_read_b32(d0, voffset_val, const_offset, False)
            self.ds_read_b32(d1, voffset_val, const_offset + 4, False)
            self.ds_read_b32(d2, voffset_val, const_offset + 8, False)
            self.ds_read_b32(d3, voffset_val, const_offset + 12, False)

        self.lds.inst_fifo.append(impl)

    def ds_read2_b64(self, dst: VgprRange, voffset: Vgpr, offset0: int, offset1: int):
        voffset_val = self._get_v_inst_src_val(voffset)
        d0, d1, d2, d3 = dst.split()

        def impl():
            self.ds_read_b32(d0, voffset_val, offset0 * 8, False)
            self.ds_read_b32(d1, voffset_val, offset0 * 8 + 4, False)
            self.ds_read_b32(d2, voffset_val, offset1 * 8, False)
            self.ds_read_b32(d3, voffset_val, offset1 * 8 + 4, False)

        self.lds.inst_fifo.append(impl)

    ds_load_b32 = ds_read_b32
    ds_load_b64 = ds_read_b64
    ds_load_b128 = ds_read_b128
    ds_store_b32 = ds_write_b32
    ds_store_b64 = ds_write_b64
    ds_store_b128 = ds_write_b128

    def s_load_b128(self, dst: SgprRange, base: SgprRange, const_offset: int = 0):
        self.s_load_dwordx4(dst, base, const_offset)

    def s_load_b32(self, dst: Sgpr, base: SgprRange, const_offset: int = 0):
        self.s_load_dword(dst, base, const_offset, push_fifo=True)

    def s_load_dword(self, dst: Sgpr, src: SgprRange, offset: int, push_fifo=False):
        assert src.size == 2

        def impl():
            srd0, srd1 = src.split()
            addr0 = self._get_v_inst_src_val(srd0)[0]
            addr1 = self._get_v_inst_src_val(srd1)[0]
            addr = ((addr1 << 32) | addr0) + offset
            self.s[dst.index] = int.from_bytes(self.smem.mem[addr : addr + 4], "little")

        if push_fifo:
            self.smem.inst_fifo.append(impl)
        else:
            impl()

    def s_load_dwordx2(self, dst: SgprRange, src: SgprRange, offset: int):
        d0, d1 = dst.split()

        def impl():
            self.s_load_dword(d0, src, offset, False)
            self.s_load_dword(d1, src, offset + 4, False)

        self.smem.inst_fifo.append(impl)

    def s_load_dwordx4(self, dst: SgprRange, src: SgprRange, offset: int):
        d0, d1, d2, d3 = dst.split()

        def impl():
            self.s_load_dword(d0, src, offset, False)
            self.s_load_dword(d1, src, offset + 4, False)
            self.s_load_dword(d2, src, offset + 8, False)
            self.s_load_dword(d3, src, offset + 12, False)

        self.smem.inst_fifo.append(impl)

    def accvgpr_to_ndarray(
        self, acc: AccVgprRange, mi_m: int, mi_n: int, mi_k: int, dtype_str="f"
    ):
        num_vert_tiles = mi_m * mi_n // self.wavefront_size // 4
        result = []

        for tile in range(num_vert_tiles):
            c_val = [
                self._get_v_inst_src_val(i)
                for i in acc.split()[tile * 4 : tile * 4 + 4]
            ]
            c_val = [
                [struct.unpack(dtype_str, int.to_bytes(j, 4, "little"))[0] for j in v]
                for v in c_val
            ]
            # [4, 64]
            c_val = np.array(c_val, dtype=np.float32)
            # [64, 4]
            c_val = c_val.transpose([1, 0])
            c_val = c_val.reshape([mi_n // num_vert_tiles // 4, mi_m, 4])
            c_val = c_val.transpose([1, 0, 2])
            c_val = c_val.reshape([mi_m, mi_n // num_vert_tiles])  # col-major
            result.append(c_val)
        return np.hstack(result)

    def vgpr_to_ndarray(self, v: Vgpr | VgprRange, m: int, k: int, dtype_str="f"):
        val = self._get_v_inst_src_val(v)
        val = [struct.unpack(dtype_str, int.to_bytes(i, 4, "little"))[0] for i in val]
        val = np.array(val, dtype=np.float32)
        return val.reshape([k, m])

    def v_mfma_f32_16x16x4f32(
        self, acc: AccVgprRange, a: Vgpr, b: Vgpr, c: AccVgprRange
    ):
        a_val = self.vgpr_to_ndarray(a, 16, 4)
        b_val = self.vgpr_to_ndarray(b, 16, 4)
        result = b_val.T @ a_val
        result = result
        c_val = self.accvgpr_to_ndarray(c, 16, 16, 4)
        result += c_val
        dst_acc_indices = [i.index for i in acc.split()]

        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4
                lane_idx = (col % 16) + (row // 4) * 16
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    def v_mfma_i32_32x32x16_i8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_i32_32x32x16_i8 across 64 threads in Wave64."""
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]
        c_indices = [i.index for i in c.split()]

        mat_a = np.zeros((32, 16), dtype=np.int32)
        mat_b = np.zeros((16, 32), dtype=np.int32)
        for lane in range(self.wavefront_size):
            rc = lane % 32
            k_base = (lane // 32) * 8
            for r_idx in range(len(a_indices)):
                va = self.v[a_indices[r_idx]][lane]
                vb = self.v[b_indices[r_idx]][lane]
                for byte_i in range(4):
                    ba = (va >> (byte_i * 8)) & 0xFF
                    bb = (vb >> (byte_i * 8)) & 0xFF
                    mat_a[rc, k_base + r_idx * 4 + byte_i] = ba - 256 if ba >= 128 else ba
                    mat_b[k_base + r_idx * 4 + byte_i, rc] = bb - 256 if bb >= 128 else bb

        result = (mat_a @ mat_b).T
        for col in range(32):
            for row in range(32):
                accvgpr_idx = row % 4 + (row // 8) * 4
                lane_idx = (col % 32) + ((row % 8) // 4) * 32
                c_u32 = self.a[c_indices[accvgpr_idx]][lane_idx] & 0xFFFFFFFF
                c_i32 = c_u32 - 0x100000000 if (c_u32 & 0x80000000) else c_u32
                tot = (int(result[col, row]) + c_i32) & 0xFFFFFFFF
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = tot

    def v_mfma_i32_16x16x32_i8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_i32_16x16x32_i8 across 64 threads in Wave64."""
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]
        c_indices = [i.index for i in c.split()]

        mat_a = np.zeros((16, 32), dtype=np.int32)
        mat_b = np.zeros((32, 16), dtype=np.int32)
        for lane in range(self.wavefront_size):
            rc = lane % 16
            k_base = (lane // 16) * 8
            for r_idx in range(len(a_indices)):
                va = self.v[a_indices[r_idx]][lane]
                vb = self.v[b_indices[r_idx]][lane]
                for byte_i in range(4):
                    ba = (va >> (byte_i * 8)) & 0xFF
                    bb = (vb >> (byte_i * 8)) & 0xFF
                    mat_a[rc, k_base + r_idx * 4 + byte_i] = ba - 256 if ba >= 128 else ba
                    mat_b[k_base + r_idx * 4 + byte_i, rc] = bb - 256 if bb >= 128 else bb

        result = (mat_a @ mat_b).T
        for col in range(16):
            for row in range(16):
                accvgpr_idx = row % 4
                lane_idx = (col % 16) + (row // 4) * 16
                c_u32 = self.a[c_indices[accvgpr_idx]][lane_idx] & 0xFFFFFFFF
                c_i32 = c_u32 - 0x100000000 if (c_u32 & 0x80000000) else c_u32
                tot = (int(result[col, row]) + c_i32) & 0xFFFFFFFF
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = tot

    def v_mfma_f32_32x32x2f32(
        self, acc: AccVgprRange, a: Vgpr, b: Vgpr, c: AccVgprRange
    ):
        a_val = self.vgpr_to_ndarray(a, 32, 2)
        b_val = self.vgpr_to_ndarray(b, 32, 2)
        result = b_val.T @ a_val
        result = result
        c_val = self.accvgpr_to_ndarray(c, 32, 32, 2)
        result += c_val
        dst_acc_indices = [i.index for i in acc.split()]

        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4 + (row // 8) * 4
                lane_idx = (col % 32) + ((row % 8) // 4) * 32
                assert accvgpr_idx < 16
                assert lane_idx < self.wavefront_size
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    @staticmethod
    def _unpack_fp16(u16: int) -> float:
        return struct.unpack("e", int.to_bytes(u16, 2, "little"))[0]

    @staticmethod
    def _unpack_bf16(u16: int) -> float:
        return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]

    @staticmethod
    def _pack_fp8_e4m3_fnuz(f: float) -> int:
        if math.isnan(f):
            return 0x80
        if f == 0.0:
            return 0x00
        sign = 0x80 if f < 0.0 else 0x00
        af = abs(f)
        if af >= 240.0:
            return sign | 0x7F
        m_norm, exp_unbiased = math.frexp(af)
        be = (exp_unbiased - 1) + 8
        if be >= 1:
            frac = 2.0 * m_norm - 1.0
            mant = int(round(frac * 8.0))
            if mant >= 8:
                mant = 0
                be += 1
            if be > 15:
                return sign | 0x7F
            return sign | (be << 3) | mant
        mant = int(round(af * 1024.0))
        if mant >= 8:
            return sign | (1 << 3)
        if mant == 0:
            return 0x00
        return sign | mant

    @staticmethod
    def _unpack_fp8_e4m3_fnuz(u8: int) -> float:
        b = u8 & 0xFF
        if b == 0x80:
            return float("nan")
        if b == 0x00:
            return 0.0
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            return sign * mant * (2.0 ** -10)
        return sign * (2.0 ** (exp - 8)) * (1.0 + mant / 8.0)

    @staticmethod
    def _unpack_bf8_e5m2_fnuz(u8: int) -> float:
        b = u8 & 0xFF
        if b == 0x80:
            return float("nan")
        if b == 0x00:
            return 0.0
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x3
        if exp == 0:
            return sign * mant * (2.0 ** -17)
        return sign * (2.0 ** (exp - 16)) * (1.0 + mant / 4.0)

    @staticmethod
    def _round_f32_to_tf32(u32: int) -> float:
        u = u32 & 0xFFFFFFFF
        if (u & 0x7F800000) == 0x7F800000:
            return GcnVirtualMachine.gpr_val_to_float(u)
        return GcnVirtualMachine.gpr_val_to_float(u & 0xFFFFE000)

    @staticmethod
    def _unpack_fp8_e4m3fn(value: int) -> float:
        sign = -1.0 if value & 0x80 else 1.0
        exponent, fraction = (value >> 3) & 15, value & 7
        if exponent == 15 and fraction == 7:
            return float("nan")
        if exponent == 0:
            return sign * math.ldexp(fraction, -9)
        return sign * math.ldexp(1.0 + fraction / 8.0, exponent - 7)

    def _emulate_gfx12_wmma(self, dst, a, b, c, element_bits, decode):
        if self.wavefront_size != 32:
            raise ValueError("gfx12 WMMA simulation requires Wave32")
        per_word = 32 // element_bits
        mask = (1 << element_bits) - 1
        a_matrix = np.empty((16, 16), dtype=np.float32)
        b_matrix = np.empty((16, 16), dtype=np.float32)
        c_matrix = np.empty((16, 16), dtype=np.float32)
        for lane in range(32):
            group, index = divmod(lane, 16)
            # Groups alternate runs of four K elements. A uses the lane for
            # its row, while B uses it for its column.
            for element in range(8):
                word, slot = divmod(element, per_word)
                k = (element // 4) * 8 + group * 4 + element % 4
                shift = slot * element_bits
                a_matrix[index, k] = decode((self.v[a.index + word][lane] >> shift) & mask)
                b_matrix[k, index] = decode((self.v[b.index + word][lane] >> shift) & mask)
                c_matrix[group * 8 + element, index] = self.gpr_val_to_float(
                    self.v[c.index + element][lane]
                )

        result = a_matrix @ b_matrix + c_matrix
        for lane in range(32):
            group, column = divmod(lane, 16)
            for register in range(8):
                self.v[dst.index + register][lane] = self.float_to_gpr_val(
                    result[group * 8 + register, column]
                )

    def v_wmma_f32_16x16x16_bf16(self, dst: VgprRange, a: VgprRange, b: VgprRange, c: VgprRange):
        self._emulate_gfx12_wmma(dst, a, b, c, 16, self._unpack_bf16)

    def v_wmma_f32_16x16x16_fp8_fp8(self, dst: VgprRange, a: VgprRange, b: VgprRange, c: VgprRange):
        self._emulate_gfx12_wmma(dst, a, b, c, 8, self._unpack_fp8_e4m3fn)

    def _emulate_mfma_32x32x8_16bit(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange, unpack_fn
    ):
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]

        mat_a = np.zeros((32, 8), dtype=np.float32)
        for lane in range(self.wavefront_size):
            row = lane % 32
            k_base = (lane // 32) * 4
            for r_idx in range(len(a_indices)):
                val_u32 = self.v[a_indices[r_idx]][lane]
                mat_a[row, k_base + r_idx * 2] = unpack_fn(val_u32 & 0xFFFF)
                mat_a[row, k_base + r_idx * 2 + 1] = unpack_fn((val_u32 >> 16) & 0xFFFF)

        mat_b = np.zeros((8, 32), dtype=np.float32)
        for lane in range(self.wavefront_size):
            col = lane % 32
            k_base = (lane // 32) * 4
            for r_idx in range(len(b_indices)):
                val_u32 = self.v[b_indices[r_idx]][lane]
                mat_b[k_base + r_idx * 2, col] = unpack_fn(val_u32 & 0xFFFF)
                mat_b[k_base + r_idx * 2 + 1, col] = unpack_fn((val_u32 >> 16) & 0xFFFF)

        result = (mat_a @ mat_b).T
        c_val = self.accvgpr_to_ndarray(c, 32, 32, 2)
        result += c_val

        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4 + (row // 8) * 4
                lane_idx = (col % 32) + ((row % 8) // 4) * 32
                assert accvgpr_idx < 16
                assert lane_idx < self.wavefront_size
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    def v_mfma_f32_32x32x8f16(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        """Emulates CDNA v_mfma_f32_32x32x8f16 across 64 threads in Wave64."""
        self._emulate_mfma_32x32x8_16bit(acc, a, b, c, self._unpack_fp16)

    def v_mfma_f32_32x32x8bf16_1k(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        """Emulates CDNA v_mfma_f32_32x32x8bf16_1k across 64 threads in Wave64."""
        self._emulate_mfma_32x32x8_16bit(acc, a, b, c, self._unpack_bf16)

    def _emulate_mfma_16x16x16_16bit(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange, unpack_fn
    ):
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]

        mat_a = np.zeros((16, 16), dtype=np.float32)
        for lane in range(self.wavefront_size):
            row = lane % 16
            k_base = (lane // 16) * 4
            for r_idx in range(len(a_indices)):
                val_u32 = self.v[a_indices[r_idx]][lane]
                mat_a[row, k_base + r_idx * 2] = unpack_fn(val_u32 & 0xFFFF)
                mat_a[row, k_base + r_idx * 2 + 1] = unpack_fn((val_u32 >> 16) & 0xFFFF)

        mat_b = np.zeros((16, 16), dtype=np.float32)
        for lane in range(self.wavefront_size):
            col = lane % 16
            k_base = (lane // 16) * 4
            for r_idx in range(len(b_indices)):
                val_u32 = self.v[b_indices[r_idx]][lane]
                mat_b[k_base + r_idx * 2, col] = unpack_fn(val_u32 & 0xFFFF)
                mat_b[k_base + r_idx * 2 + 1, col] = unpack_fn((val_u32 >> 16) & 0xFFFF)

        result = (mat_a @ mat_b).T
        c_val = self.accvgpr_to_ndarray(c, 16, 16, 4)
        result += c_val

        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4
                lane_idx = (col % 16) + (row // 4) * 16
                assert accvgpr_idx < 4
                assert lane_idx < self.wavefront_size
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    def v_mfma_f32_16x16x16f16(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        """Emulates CDNA v_mfma_f32_16x16x16f16 across 64 threads in Wave64."""
        self._emulate_mfma_16x16x16_16bit(acc, a, b, c, self._unpack_fp16)

    def v_mfma_f32_16x16x16bf16_1k(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange
    ):
        """Emulates CDNA v_mfma_f32_16x16x16bf16_1k across 64 threads in Wave64."""
        self._emulate_mfma_16x16x16_16bit(acc, a, b, c, self._unpack_bf16)

    def _emulate_mfma_32x32x16_8bit(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange, unpack_a, unpack_b
    ):
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]

        mat_a = np.zeros((32, 16), dtype=np.float32)
        for lane in range(self.wavefront_size):
            row = lane % 32
            k_base = (lane // 32) * 8
            for r_idx in range(len(a_indices)):
                val_u32 = self.v[a_indices[r_idx]][lane]
                for byte_i in range(4):
                    mat_a[row, k_base + r_idx * 4 + byte_i] = unpack_a(
                        (val_u32 >> (byte_i * 8)) & 0xFF
                    )

        mat_b = np.zeros((16, 32), dtype=np.float32)
        for lane in range(self.wavefront_size):
            col = lane % 32
            k_base = (lane // 32) * 8
            for r_idx in range(len(b_indices)):
                val_u32 = self.v[b_indices[r_idx]][lane]
                for byte_i in range(4):
                    mat_b[k_base + r_idx * 4 + byte_i, col] = unpack_b(
                        (val_u32 >> (byte_i * 8)) & 0xFF
                    )

        result = (mat_a @ mat_b).T
        c_val = self.accvgpr_to_ndarray(c, 32, 32, 16)
        result += c_val

        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4 + (row // 8) * 4
                lane_idx = (col % 32) + ((row % 8) // 4) * 32
                assert accvgpr_idx < 16
                assert lane_idx < self.wavefront_size
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    def _emulate_mfma_16x16x32_8bit(
        self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange, unpack_a, unpack_b
    ):
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]

        mat_a = np.zeros((16, 32), dtype=np.float32)
        for lane in range(self.wavefront_size):
            row = lane % 16
            k_base = (lane // 16) * 8
            for r_idx in range(len(a_indices)):
                val_u32 = self.v[a_indices[r_idx]][lane]
                for byte_i in range(4):
                    mat_a[row, k_base + r_idx * 4 + byte_i] = unpack_a(
                        (val_u32 >> (byte_i * 8)) & 0xFF
                    )

        mat_b = np.zeros((32, 16), dtype=np.float32)
        for lane in range(self.wavefront_size):
            col = lane % 16
            k_base = (lane // 16) * 8
            for r_idx in range(len(b_indices)):
                val_u32 = self.v[b_indices[r_idx]][lane]
                for byte_i in range(4):
                    mat_b[k_base + r_idx * 4 + byte_i, col] = unpack_b(
                        (val_u32 >> (byte_i * 8)) & 0xFF
                    )

        result = (mat_a @ mat_b).T
        c_val = self.accvgpr_to_ndarray(c, 16, 16, 4)
        result += c_val

        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4
                lane_idx = (col % 16) + (row // 4) * 16
                assert accvgpr_idx < 4
                assert lane_idx < self.wavefront_size
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    def v_mfma_f32_32x32x16_fp8_fp8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_32x32x16_fp8_fp8 across 64 threads in Wave64."""
        self._emulate_mfma_32x32x16_8bit(acc, a, b, c, self._unpack_fp8_e4m3_fnuz, self._unpack_fp8_e4m3_fnuz)

    def v_mfma_f32_32x32x16_bf8_bf8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_32x32x16_bf8_bf8 across 64 threads in Wave64."""
        self._emulate_mfma_32x32x16_8bit(acc, a, b, c, self._unpack_bf8_e5m2_fnuz, self._unpack_bf8_e5m2_fnuz)

    def v_mfma_f32_32x32x16_fp8_bf8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_32x32x16_fp8_bf8 across 64 threads in Wave64."""
        self._emulate_mfma_32x32x16_8bit(acc, a, b, c, self._unpack_fp8_e4m3_fnuz, self._unpack_bf8_e5m2_fnuz)

    def v_mfma_f32_32x32x16_bf8_fp8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_32x32x16_bf8_fp8 across 64 threads in Wave64."""
        self._emulate_mfma_32x32x16_8bit(acc, a, b, c, self._unpack_bf8_e5m2_fnuz, self._unpack_fp8_e4m3_fnuz)

    def v_mfma_f32_16x16x32_fp8_fp8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_16x16x32_fp8_fp8 across 64 threads in Wave64."""
        self._emulate_mfma_16x16x32_8bit(acc, a, b, c, self._unpack_fp8_e4m3_fnuz, self._unpack_fp8_e4m3_fnuz)

    def v_mfma_f32_16x16x32_bf8_bf8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_16x16x32_bf8_bf8 across 64 threads in Wave64."""
        self._emulate_mfma_16x16x32_8bit(acc, a, b, c, self._unpack_bf8_e5m2_fnuz, self._unpack_bf8_e5m2_fnuz)

    def v_mfma_f32_16x16x32_fp8_bf8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_16x16x32_fp8_bf8 across 64 threads in Wave64."""
        self._emulate_mfma_16x16x32_8bit(acc, a, b, c, self._unpack_fp8_e4m3_fnuz, self._unpack_bf8_e5m2_fnuz)

    def v_mfma_f32_16x16x32_bf8_fp8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_16x16x32_bf8_fp8 across 64 threads in Wave64."""
        self._emulate_mfma_16x16x32_8bit(acc, a, b, c, self._unpack_bf8_e5m2_fnuz, self._unpack_fp8_e4m3_fnuz)

    def v_mfma_f32_32x32x4_xf32(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_32x32x4_xf32 (TF32) across 64 threads in Wave64."""
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]

        mat_a = np.zeros((32, 4), dtype=np.float32)
        mat_b = np.zeros((4, 32), dtype=np.float32)
        for lane in range(self.wavefront_size):
            rc = lane % 32
            k_base = (lane // 32) * 2
            for r_idx in range(len(a_indices)):
                mat_a[rc, k_base + r_idx] = self._round_f32_to_tf32(self.v[a_indices[r_idx]][lane])
            for r_idx in range(len(b_indices)):
                mat_b[k_base + r_idx, rc] = self._round_f32_to_tf32(self.v[b_indices[r_idx]][lane])

        result = (mat_a @ mat_b).T + self.accvgpr_to_ndarray(c, 32, 32, 4)
        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4 + (row // 8) * 4
                lane_idx = (col % 32) + ((row % 8) // 4) * 32
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    def v_mfma_f32_16x16x8_xf32(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_f32_16x16x8_xf32 (TF32) across 64 threads in Wave64."""
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]

        mat_a = np.zeros((16, 8), dtype=np.float32)
        mat_b = np.zeros((8, 16), dtype=np.float32)
        for lane in range(self.wavefront_size):
            rc = lane % 16
            k_base = (lane // 16) * 2
            for r_idx in range(len(a_indices)):
                mat_a[rc, k_base + r_idx] = self._round_f32_to_tf32(self.v[a_indices[r_idx]][lane])
            for r_idx in range(len(b_indices)):
                mat_b[k_base + r_idx, rc] = self._round_f32_to_tf32(self.v[b_indices[r_idx]][lane])

        result = (mat_a @ mat_b).T + self.accvgpr_to_ndarray(c, 16, 16, 4)
        with np.nditer(result, flags=["multi_index"]) as it:
            for x in it:
                col, row = it.multi_index
                accvgpr_idx = row % 4
                lane_idx = (col % 16) + (row // 4) * 16
                val = int.from_bytes(struct.pack("f", float(x)), "little")
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = val

    def v_mfma_i32_32x32x16_i8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_i32_32x32x16_i8 across 64 threads in Wave64."""
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]
        c_indices = [i.index for i in c.split()]

        mat_a = np.zeros((32, 16), dtype=np.int32)
        mat_b = np.zeros((16, 32), dtype=np.int32)
        for lane in range(self.wavefront_size):
            rc = lane % 32
            k_base = (lane // 32) * 8
            for r_idx in range(len(a_indices)):
                va = self.v[a_indices[r_idx]][lane]
                vb = self.v[b_indices[r_idx]][lane]
                for byte_i in range(4):
                    ba = (va >> (byte_i * 8)) & 0xFF
                    bb = (vb >> (byte_i * 8)) & 0xFF
                    mat_a[rc, k_base + r_idx * 4 + byte_i] = ba - 256 if ba >= 128 else ba
                    mat_b[k_base + r_idx * 4 + byte_i, rc] = bb - 256 if bb >= 128 else bb

        result = (mat_a @ mat_b).T
        for col in range(32):
            for row in range(32):
                accvgpr_idx = row % 4 + (row // 8) * 4
                lane_idx = (col % 32) + ((row % 8) // 4) * 32
                c_u32 = self.a[c_indices[accvgpr_idx]][lane_idx] & 0xFFFFFFFF
                c_i32 = c_u32 - 0x100000000 if (c_u32 & 0x80000000) else c_u32
                tot = (int(result[col, row]) + c_i32) & 0xFFFFFFFF
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = tot

    def v_mfma_i32_16x16x32_i8(self, acc: AccVgprRange, a: VgprRange, b: VgprRange, c: AccVgprRange):
        """Emulates CDNA3 v_mfma_i32_16x16x32_i8 across 64 threads in Wave64."""
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        dst_acc_indices = [i.index for i in acc.split()]
        c_indices = [i.index for i in c.split()]

        mat_a = np.zeros((16, 32), dtype=np.int32)
        mat_b = np.zeros((32, 16), dtype=np.int32)
        for lane in range(self.wavefront_size):
            rc = lane % 16
            k_base = (lane // 16) * 8
            for r_idx in range(len(a_indices)):
                va = self.v[a_indices[r_idx]][lane]
                vb = self.v[b_indices[r_idx]][lane]
                for byte_i in range(4):
                    ba = (va >> (byte_i * 8)) & 0xFF
                    bb = (vb >> (byte_i * 8)) & 0xFF
                    mat_a[rc, k_base + r_idx * 4 + byte_i] = ba - 256 if ba >= 128 else ba
                    mat_b[k_base + r_idx * 4 + byte_i, rc] = bb - 256 if bb >= 128 else bb

        result = (mat_a @ mat_b).T
        for col in range(16):
            for row in range(16):
                accvgpr_idx = row % 4
                lane_idx = (col % 16) + (row // 4) * 16
                c_u32 = self.a[c_indices[accvgpr_idx]][lane_idx] & 0xFFFFFFFF
                c_i32 = c_u32 - 0x100000000 if (c_u32 & 0x80000000) else c_u32
                tot = (int(result[col, row]) + c_i32) & 0xFFFFFFFF
                self.a[dst_acc_indices[accvgpr_idx]][lane_idx] = tot

    def v_wmma_f32_16x16x16_f16(
        self, dst: VgprRange, a: VgprRange, b: VgprRange, c: VgprRange
    ):
        if self.target is not None and self.target.isa_dialect == "gfx12":
            self._emulate_gfx12_wmma(dst, a, b, c, 16, self._unpack_fp16)
        else:
            self._emulate_legacy_wmma_f16(dst, a, b, c)

    def _emulate_legacy_wmma_f16(
        self, dst: VgprRange, a: VgprRange, b: VgprRange, c: VgprRange
    ):
        """
        Preserve the original VM fragment layout for existing callers targeting gfx11.
        Input matrices A and B are 16x16 FP16.
        Accumulator C and output D are 16x16 FP32 stored in ordinary VGPRs.
        """
        num_threads = min(self.wavefront_size, 32)
        dst_indices = [reg.index for reg in dst.split()]
        a_indices = [reg.index for reg in a.split()]
        b_indices = [reg.index for reg in b.split()]
        c_indices = [reg.index for reg in c.split()]

        mat_a = np.zeros((16, 16), dtype=np.float32)
        for lane in range(num_threads):
            row = lane % 16
            k_base = (lane // 16) * 8
            for i in range(8):
                reg_idx = a_indices[i // 2]
                val_u32 = self.v[reg_idx][lane]
                shift = 16 if (i % 2 == 1) else 0
                val_u16 = (val_u32 >> shift) & 0xFFFF
                val_f = struct.unpack("e", int.to_bytes(val_u16, 2, "little"))[0]
                mat_a[row, k_base + i] = val_f

        mat_b = np.zeros((16, 16), dtype=np.float32)
        for lane in range(num_threads):
            col = lane % 16
            k_base = (lane // 16) * 8
            for i in range(8):
                reg_idx = b_indices[i // 2]
                val_u32 = self.v[reg_idx][lane]
                shift = 16 if (i % 2 == 1) else 0
                val_u16 = (val_u32 >> shift) & 0xFFFF
                val_f = struct.unpack("e", int.to_bytes(val_u16, 2, "little"))[0]
                mat_b[k_base + i, col] = val_f

        mat_c = np.zeros((16, 16), dtype=np.float32)
        for lane in range(num_threads):
            row = lane % 16
            col_base = (lane // 16) * 8
            for i in range(8):
                reg_idx = c_indices[i]
                val_u32 = self.v[reg_idx][lane]
                val_f = struct.unpack("f", int.to_bytes(val_u32, 4, "little"))[0]
                mat_c[row, col_base + i] = val_f

        mat_d = mat_a @ mat_b + mat_c

        for lane in range(num_threads):
            row = lane % 16
            col_base = (lane // 16) * 8
            for i in range(8):
                val_f = mat_d[row, col_base + i]
                val_u32 = int.from_bytes(struct.pack("f", float(val_f)), "little")
                self.v[dst_indices[i]][lane] = val_u32

    def v_readfirstlane_b32(self, dst: Sgpr, src: Vgpr):
        self.s[dst.index] = self.v[src.index][0]

    def s_sleep(self, imm: int):
        pass

    def s_getpc_b64(self, sgpr_pair: SgprRange, label: str = None):
        if label is not None:
            self.s_branch(label)
