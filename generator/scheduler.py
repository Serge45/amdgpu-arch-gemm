from __future__ import annotations
from enum import Enum, auto
from typing import List, Tuple, Dict, Optional, Callable, Iterable, Union, Set
from itertools import cycle, islice
import inspect
from generator.generator import (
    GpuContext,
    Gpr,
    GprRange,
    Vgpr,
    VgprRange,
    Sgpr,
    SgprRange,
    AccVgpr,
    AccVgprRange,
)
from generator.reg_allocator import VirtualGpr


class InstType(Enum):
    VMEM_LOAD = auto()      # Global memory buffer_load
    VMEM_STORE = auto()     # Global memory buffer_store
    LDS_READ = auto()       # Local Data Share ds_read
    LDS_WRITE = auto()      # Local Data Share ds_write
    MFMA_COMPUTE = auto()   # Matrix core compute (v_mfma_*)
    VALU = auto()           # General vector ALU instruction
    SALU = auto()           # General scalar ALU instruction
    WAITCNT = auto()        # Synchronization s_waitcnt
    BARRIER = auto()        # Workgroup barrier s_barrier
    OTHER = auto()


class BufferTokenType(Enum):
    VMEM_VGPR = auto()       # Global load destination VGPR buffer (g_buf[stage])
    LDS_PARTITION = auto()   # LDS memory partition (ping / pong)
    VALU_VGPR = auto()       # Registers feeding MFMA compute (valu_a/valu_b)


class BufferToken:
    """
    Represents a versioned memory or register buffer slot in multi-buffering.
    Used by the DAG scheduler to track cross-iteration RAW and WAR dependencies.
    """
    def __init__(self, token_type: BufferTokenType, slot_id: int, version: int = 0):
        self.token_type = token_type
        self.slot_id = slot_id
        self.version = version

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BufferToken):
            return False
        return (
            self.token_type == other.token_type
            and self.slot_id == other.slot_id
            and self.version == other.version
        )

    def __hash__(self) -> int:
        return hash((self.token_type, self.slot_id, self.version))

    def __repr__(self) -> str:
        return f"BufferToken({self.token_type.name}, slot={self.slot_id}, v={self.version})"


class InstructionNode:
    """
    Represents an instruction in the scheduling graph.
    Tracks def/use registers, instruction category, hardware latency, and buffer tokens.
    """
    def __init__(
        self,
        inst_type: InstType,
        emit_fn: Callable[[GpuContext], None] | Callable[[], None],
        def_regs: Optional[List[Union[Gpr, GprRange, VirtualGpr]]] = None,
        use_regs: Optional[List[Union[Gpr, GprRange, VirtualGpr]]] = None,
        produced_tokens: Optional[List[BufferToken]] = None,
        consumed_tokens: Optional[List[BufferToken]] = None,
        latency: int = 4,
        issue_latency: int = 4,
        desc: str = "",
        is_post_mfma: bool = False,
        group_idx: Optional[int] = None,
        dword_idx: Optional[int] = None,
    ):
        self.inst_type = inst_type
        self.emit_fn = emit_fn
        self.def_regs = def_regs or []
        self.use_regs = use_regs or []
        self.produced_tokens = produced_tokens or []
        self.consumed_tokens = consumed_tokens or []
        self.latency = latency
        self.issue_latency = issue_latency
        self.desc = desc
        self.is_post_mfma = is_post_mfma
        self.group_idx = group_idx
        self.dword_idx = dword_idx

        # Graph connectivity for DAG scheduling
        self.predecessors: Set[InstructionNode] = set()
        self.successors: Set[InstructionNode] = set()
        self.priority: float = 0.0

    def emit(self, ctx: GpuContext):
        sig = inspect.signature(self.emit_fn)
        if len(sig.parameters) == 0:
            self.emit_fn()
        else:
            self.emit_fn(ctx)

    def __repr__(self) -> str:
        return f"InstructionNode({self.inst_type.name}, desc='{self.desc}')"


class SchedulingPolicy(Enum):
    ROUNDROBIN = auto()      # Original legacy round-robin interleaving (100% backward compatible)
    DAG_PIPELINE = auto()    # Dependency DAG + critical path list modulo scheduling
    INTERLEAVED = auto()     # Interleave memory reads, compute, and global loads (latency hiding)
    COLUMN_PIPELINE = auto() # Fine-grained per-column scoreboard pipelining (hides LDS latency)
    EARLY_ISSUE = auto()     # Issue all loads up front, wait, then execute compute
    SEQUENTIAL = auto()      # Issue in strictly sequential order


class InFlightOp:
    def __init__(self, node: InstructionNode, issue_cycle: int, finish_cycle: int, reg_keys: List[int]):
        self.node = node
        self.issue_cycle = issue_cycle
        self.finish_cycle = finish_cycle
        self.reg_keys = reg_keys


class WaitcntTracker:
    """
    Tracks in-flight VMEM and LDS instructions to optimize and minimize s_waitcnt stalls.
    Maintains a virtual cycle scoreboard to determine whether data has already arrived
    in hardware registers, emitting s_waitcnt with exact remaining counters only when
    strictly necessary.
    """
    def __init__(self):
        self.current_cycle: int = 0
        self.in_flight_lgkm: List[InFlightOp] = []
        self.in_flight_vmem: List[InFlightOp] = []
        self.reg_ready_cycle: Dict[int, int] = {}
        self.reg_producer: Dict[int, InFlightOp] = {}
        # Hardware guaranteed counter state: lowest threshold guaranteed by prior waitcnt
        self.guaranteed_vmcnt: Optional[int] = None
        self.guaranteed_lgkmcnt: Optional[int] = None
        # Legacy tracking for compatibility
        self.active_vmem_loads: int = 0
        self.active_lgkm_ops: int = 0
        self.pending_defs: Dict[int, InstType] = {}

    def _get_reg_keys(self, reg: Union[Gpr, GprRange, VirtualGpr, str, int]) -> List[Any]:
        if isinstance(reg, str):
            return [reg]
        elif isinstance(reg, int):
            return [f"v{reg}"]
        elif isinstance(reg, VirtualGpr):
            if reg.physical_index is not None:
                return [f"v{reg.physical_index + i}" for i in range(reg.size)]
            return [reg.name]
        elif isinstance(reg, GprRange):
            prefix = "a" if "Acc" in type(reg).__name__ else ("s" if "Sgpr" in type(reg).__name__ else "v")
            return [f"{prefix}{reg.index + i}" for i in range(reg.size)]
        elif isinstance(reg, Gpr):
            prefix = "a" if "Acc" in type(reg).__name__ else ("s" if "Sgpr" in type(reg).__name__ else "v")
            return [f"{prefix}{reg.index}"]
        return []

    def record_issue(self, node: InstructionNode):
        """Records an issued instruction and tracks its in-flight status and latency."""
        self.current_cycle += getattr(node, "issue_latency", 2)
        finish_cycle = self.current_cycle + node.latency
        reg_keys: List[Any] = []
        for reg in node.def_regs:
            reg_keys.extend(self._get_reg_keys(reg))

        if node.inst_type == InstType.VMEM_LOAD:
            self.guaranteed_vmcnt = None
            op = InFlightOp(node, self.current_cycle, finish_cycle, reg_keys)
            self.in_flight_vmem.append(op)
            for k in reg_keys:
                self.reg_ready_cycle[k] = finish_cycle
                self.reg_producer[k] = op
                self.pending_defs[k] = InstType.VMEM_LOAD
            self.active_vmem_loads = len(self.in_flight_vmem)

        elif node.inst_type in (InstType.LDS_READ, InstType.LDS_WRITE):
            self.guaranteed_lgkmcnt = None
            op = InFlightOp(node, self.current_cycle, finish_cycle, reg_keys)
            self.in_flight_lgkm.append(op)
            for k in reg_keys:
                self.reg_ready_cycle[k] = finish_cycle
                self.reg_producer[k] = op
                self.pending_defs[k] = node.inst_type
            self.active_lgkm_ops = len(self.in_flight_lgkm)

        elif node.inst_type == InstType.MFMA_COMPUTE:
            for k in reg_keys:
                self.reg_ready_cycle[k] = finish_cycle

    def record_waitcnt(self, vmcnt: Optional[int] = None, lgkmcnt: Optional[int] = None):
        """Explicitly records that an external s_waitcnt was issued to update guaranteed state."""
        if vmcnt is not None:
            self.guaranteed_vmcnt = vmcnt
            num_to_retire = len(self.in_flight_vmem) - vmcnt
            if num_to_retire > 0:
                retired = self.in_flight_vmem[:num_to_retire]
                self.in_flight_vmem = self.in_flight_vmem[num_to_retire:]
                for op in retired:
                    for k in op.reg_keys:
                        if self.reg_producer.get(k) is op:
                            del self.reg_producer[k]
                            self.pending_defs.pop(k, None)
                self.active_vmem_loads = len(self.in_flight_vmem)
        if lgkmcnt is not None:
            self.guaranteed_lgkmcnt = lgkmcnt
            num_to_retire = len(self.in_flight_lgkm) - lgkmcnt
            if num_to_retire > 0:
                retired = self.in_flight_lgkm[:num_to_retire]
                self.in_flight_lgkm = self.in_flight_lgkm[num_to_retire:]
                for op in retired:
                    for k in op.reg_keys:
                        if self.reg_producer.get(k) is op:
                            del self.reg_producer[k]
                            self.pending_defs.pop(k, None)
                self.active_lgkm_ops = len(self.in_flight_lgkm)

    def check_and_emit_wait_for_uses(self, ctx: GpuContext, node: InstructionNode):
        """
        Inspects node.use_regs. If any register is still pending from an in-flight
        load and has not completed at the current virtual cycle, emits an optimal
        s_waitcnt with the exact remaining counter threshold.
        """
        needed_lgkm_wait: Optional[int] = None
        needed_vmem_wait: Optional[int] = None
        target_cycle = self.current_cycle

        for reg in node.use_regs:
            for k in self._get_reg_keys(reg):
                op = self.reg_producer.get(k)
                if op is not None:
                    target_cycle = max(target_cycle, op.finish_cycle)
                    if op in self.in_flight_lgkm:
                        idx = self.in_flight_lgkm.index(op)
                        remaining = len(self.in_flight_lgkm) - 1 - idx
                        if needed_lgkm_wait is None or remaining < needed_lgkm_wait:
                            needed_lgkm_wait = remaining
                    elif op in self.in_flight_vmem:
                        idx = self.in_flight_vmem.index(op)
                        remaining = len(self.in_flight_vmem) - 1 - idx
                        if needed_vmem_wait is None or remaining < needed_vmem_wait:
                            needed_vmem_wait = remaining
                else:
                    # Fallback if pending_defs was set without InFlightOp
                    p_type = self.pending_defs.get(k)
                    if p_type == InstType.VMEM_LOAD:
                        needed_vmem_wait = 0
                    elif p_type == InstType.LDS_READ:
                        needed_lgkm_wait = 0

        # Deduplicate against hardware-guaranteed thresholds
        emit_vm = needed_vmem_wait
        if emit_vm is not None and self.guaranteed_vmcnt is not None and emit_vm >= self.guaranteed_vmcnt:
            emit_vm = None

        if needed_lgkm_wait is not None and needed_lgkm_wait > 15:
            needed_lgkm_wait = 15

        emit_lgkm = needed_lgkm_wait
        if emit_lgkm is not None and self.guaranteed_lgkmcnt is not None and emit_lgkm >= self.guaranteed_lgkmcnt:
            emit_lgkm = None

        if emit_vm is not None or emit_lgkm is not None:
            ctx.s_waitcnt(vmcnt=emit_vm, lgkmcnt=emit_lgkm)
            if emit_vm is not None:
                self.guaranteed_vmcnt = emit_vm
            if emit_lgkm is not None:
                self.guaranteed_lgkmcnt = emit_lgkm

        self.current_cycle = max(self.current_cycle, target_cycle)

        if needed_vmem_wait is not None:
            num_to_retire = len(self.in_flight_vmem) - needed_vmem_wait
            retired = self.in_flight_vmem[:num_to_retire]
            self.in_flight_vmem = self.in_flight_vmem[num_to_retire:]
            for op in retired:
                for k in op.reg_keys:
                    if self.reg_producer.get(k) is op:
                        del self.reg_producer[k]
                        self.pending_defs.pop(k, None)
            self.active_vmem_loads = len(self.in_flight_vmem)

        if needed_lgkm_wait is not None:
            num_to_retire = len(self.in_flight_lgkm) - needed_lgkm_wait
            retired = self.in_flight_lgkm[:num_to_retire]
            self.in_flight_lgkm = self.in_flight_lgkm[num_to_retire:]
            for op in retired:
                for k in op.reg_keys:
                    if self.reg_producer.get(k) is op:
                        del self.reg_producer[k]
                        self.pending_defs.pop(k, None)
            self.active_lgkm_ops = len(self.in_flight_lgkm)

    def get_needed_lgkm_wait(self, nodes: List[InstructionNode]) -> Optional[int]:
        """Calculates needed lgkmcnt threshold for consumed LDS reads without emitting."""
        needed: Optional[int] = None
        for node in nodes:
            for reg in node.use_regs:
                for k in self._get_reg_keys(reg):
                    op = self.reg_producer.get(k)
                    if op is not None and op in self.in_flight_lgkm:
                        idx = self.in_flight_lgkm.index(op)
                        remaining = len(self.in_flight_lgkm) - 1 - idx
                        if needed is None or remaining < needed:
                            needed = remaining
                    elif self.pending_defs.get(k) == InstType.LDS_READ:
                        needed = 0
        if needed is not None and needed > 15:
            needed = 15
        return needed

    def emit_combined_waitcnt(self, ctx: GpuContext, vmcnt: Optional[int] = None, lgkmcnt: Optional[int] = None):
        """Emits a single s_waitcnt combining vmcnt and lgkmcnt, updating internal scoreboard."""
        emit_vm = vmcnt
        if emit_vm is not None and self.guaranteed_vmcnt is not None and emit_vm >= self.guaranteed_vmcnt:
            emit_vm = None

        emit_lgkm = lgkmcnt
        if emit_lgkm is not None and self.guaranteed_lgkmcnt is not None and emit_lgkm >= self.guaranteed_lgkmcnt:
            emit_lgkm = None

        if emit_vm is not None or emit_lgkm is not None:
            ctx.s_waitcnt(vmcnt=emit_vm, lgkmcnt=emit_lgkm)
            if emit_vm is not None:
                self.record_waitcnt(vmcnt=emit_vm)
            if emit_lgkm is not None:
                self.record_waitcnt(lgkmcnt=emit_lgkm)

    def wait_all_reads_for_nodes(self, ctx: GpuContext, nodes: List[InstructionNode]):
        """
        Batches waitcnt for all in-flight LDS reads consumed by a set of nodes (e.g. all MFMAs in a step).
        Emits AT MOST ONE s_waitcnt lgkmcnt(remaining) instead of separate waitcnts per instruction.
        """
        needed_lgkm_wait: Optional[int] = None
        target_cycle = self.current_cycle
        for node in nodes:
            for reg in node.use_regs:
                for k in self._get_reg_keys(reg):
                    op = self.reg_producer.get(k)
                    if op is not None and op in self.in_flight_lgkm:
                        target_cycle = max(target_cycle, op.finish_cycle)
                        idx = self.in_flight_lgkm.index(op)
                        remaining = len(self.in_flight_lgkm) - 1 - idx
                        if needed_lgkm_wait is None or remaining < needed_lgkm_wait:
                            needed_lgkm_wait = remaining
                    elif self.pending_defs.get(k) == InstType.LDS_READ:
                        needed_lgkm_wait = 0

        if needed_lgkm_wait is not None:
            if needed_lgkm_wait > 15:
                needed_lgkm_wait = 15

            emit_lgkm = needed_lgkm_wait
            if emit_lgkm is not None and self.guaranteed_lgkmcnt is not None and emit_lgkm >= self.guaranteed_lgkmcnt:
                emit_lgkm = None

            if emit_lgkm is not None:
                ctx.s_waitcnt(lgkmcnt=emit_lgkm)
                self.guaranteed_lgkmcnt = emit_lgkm

            self.current_cycle = max(self.current_cycle, target_cycle)
            num_to_retire = len(self.in_flight_lgkm) - needed_lgkm_wait
            retired = self.in_flight_lgkm[:num_to_retire]
            self.in_flight_lgkm = self.in_flight_lgkm[num_to_retire:]
            for op in retired:
                for k in op.reg_keys:
                    if self.reg_producer.get(k) is op:
                        del self.reg_producer[k]
                        self.pending_defs.pop(k, None)
            self.active_lgkm_ops = len(self.in_flight_lgkm)

    def sync_all(self, ctx: GpuContext, vmcnt: bool = True, lgkmcnt: bool = True):
        """Forces synchronization of all outstanding memory operations."""
        v_arg = 0 if (vmcnt and len(self.in_flight_vmem) > 0) else None
        l_arg = 0 if (lgkmcnt and len(self.in_flight_lgkm) > 0) else None
        if v_arg is not None and self.guaranteed_vmcnt == 0:
            v_arg = None
        if l_arg is not None and self.guaranteed_lgkmcnt == 0:
            l_arg = None
        if v_arg is not None or l_arg is not None:
            ctx.s_waitcnt(vmcnt=v_arg, lgkmcnt=l_arg)
            if v_arg is not None:
                self.guaranteed_vmcnt = v_arg
                for op in self.in_flight_vmem:
                    self.current_cycle = max(self.current_cycle, op.finish_cycle)
                    for k in op.reg_keys:
                        if self.reg_producer.get(k) is op:
                            del self.reg_producer[k]
                            self.pending_defs.pop(k, None)
                self.in_flight_vmem.clear()
                self.active_vmem_loads = 0
            if l_arg is not None:
                self.guaranteed_lgkmcnt = l_arg
                for op in self.in_flight_lgkm:
                    self.current_cycle = max(self.current_cycle, op.finish_cycle)
                    for k in op.reg_keys:
                        if self.reg_producer.get(k) is op:
                            del self.reg_producer[k]
                            self.pending_defs.pop(k, None)
                self.in_flight_lgkm.clear()
                self.active_lgkm_ops = 0



class ModuloPipelineScheduler:
    """
    Modulo software pipelining scheduler for GEMM mainloop.
    Supports both the original roundrobin interleaving (for full backward compatibility)
    and dependency-graph (DAG) priority list scheduling.
    """
    def __init__(
        self,
        policy: SchedulingPolicy = SchedulingPolicy.ROUNDROBIN,
        wave_tiling: Tuple[int, int] = (2, 2),
    ):
        self.policy = policy
        self.wave_tiling = wave_tiling

    @staticmethod
    def roundrobin(*iterables: Iterable[Optional[InstructionNode]]) -> Iterable[InstructionNode]:
        """Round-robin interleaves non-empty instructions across multiple streams."""
        iterators = [iter(it) for it in iterables]
        for num_active in range(len(iterators), 0, -1):
            cycle_iter = cycle(islice(iterators, num_active))
            while iterators:
                try:
                    it = next(cycle_iter)
                    item = next(it)
                    if item is not None:
                        yield item
                except StopIteration:
                    iterators = [i for i in iterators if i != it]
                    break

    def build_dag(self, all_nodes: List[InstructionNode]):
        """
        Builds def-use data dependency edges (RAW, WAR, WAW) and BufferToken edges
        between instruction nodes.
        """
        for node in all_nodes:
            node.predecessors.clear()
            node.successors.clear()

        tracker = WaitcntTracker()
        last_def_node: Dict[int, InstructionNode] = {}
        last_use_nodes: Dict[int, List[InstructionNode]] = {}
        token_producer: Dict[BufferToken, InstructionNode] = {}
        token_consumers: Dict[BufferToken, List[InstructionNode]] = {}

        for node in all_nodes:
            # 1. Register RAW dependencies (use after def)
            for reg in node.use_regs:
                for k in tracker._get_reg_keys(reg):
                    if k in last_def_node:
                        pred = last_def_node[k]
                        if pred is not node:
                            node.predecessors.add(pred)
                            pred.successors.add(node)

            # 2. Register WAR dependencies (def after use)
            for reg in node.def_regs:
                for k in tracker._get_reg_keys(reg):
                    if k in last_use_nodes:
                        for pred in last_use_nodes[k]:
                            if pred is not node:
                                node.predecessors.add(pred)
                                pred.successors.add(node)

            # 3. Register WAW dependencies (def after def)
            for reg in node.def_regs:
                for k in tracker._get_reg_keys(reg):
                    if k in last_def_node:
                        pred = last_def_node[k]
                        if pred is not node:
                            node.predecessors.add(pred)
                            pred.successors.add(node)

            # 4. BufferToken RAW (consumed token produced by earlier node)
            for tok in node.consumed_tokens:
                if tok in token_producer:
                    pred = token_producer[tok]
                    if pred is not node:
                        node.predecessors.add(pred)
                        pred.successors.add(node)

            # 5. BufferToken WAR (produced token must not overwrite before consumed)
            for tok in node.produced_tokens:
                if tok in token_consumers:
                    for pred in token_consumers[tok]:
                        if pred is not node:
                            node.predecessors.add(pred)
                            pred.successors.add(node)

            # Update book-keeping
            for reg in node.def_regs:
                for k in tracker._get_reg_keys(reg):
                    last_def_node[k] = node
                    last_use_nodes[k] = []
            for reg in node.use_regs:
                for k in tracker._get_reg_keys(reg):
                    last_use_nodes.setdefault(k, []).append(node)

            for tok in node.produced_tokens:
                token_producer[tok] = node
                token_consumers[tok] = []
            for tok in node.consumed_tokens:
                token_consumers.setdefault(tok, []).append(node)

        # Compute priority scores via reverse topological critical path height
        for node in reversed(all_nodes):
            max_succ_prio = max((s.priority for s in node.successors), default=0.0)
            type_weight = 1.0
            if node.inst_type == InstType.VMEM_LOAD:
                type_weight = 10.0
            elif node.inst_type == InstType.LDS_READ:
                type_weight = 4.0
            node.priority = node.latency * type_weight + max_succ_prio

    def schedule_loop_step(
        self,
        ctx: GpuContext,
        tracker: WaitcntTracker,
        lr_nodes_a: List[InstructionNode],
        lr_nodes_b: List[InstructionNode],
        mfma_nodes: List[InstructionNode],
        gl_nodes: Optional[List[InstructionNode]] = None,
        lw_nodes: Optional[List[InstructionNode]] = None,
        col_premise_reads: Optional[List[InstructionNode]] = None,
        col_premise_reads_a: Optional[List[InstructionNode]] = None,
        vmcnt_wait: Optional[int] = None,
        perm_nodes_a: Optional[List[InstructionNode]] = None,
        reload_nodes: Optional[List[InstructionNode]] = None,
    ):
        """
        Schedules a single unrolled K-step using the configured SchedulingPolicy.
        Supports ROUNDROBIN (legacy 100% compatibility), DAG_PIPELINE (priority list DAG),
        COLUMN_PIPELINE, and EARLY_ISSUE.
        """
        gl_nodes = gl_nodes or []
        lw_nodes = lw_nodes or []
        reload_nodes = reload_nodes or []
        col_premise_reads = col_premise_reads or []
        col_premise_reads_a = col_premise_reads_a or []
        perm_nodes_a = perm_nodes_a or []

        if col_premise_reads and self.policy != SchedulingPolicy.COLUMN_PIPELINE:
            lr_nodes_b = col_premise_reads + lr_nodes_b
        if col_premise_reads_a and self.policy != SchedulingPolicy.COLUMN_PIPELINE:
            lr_nodes_a = col_premise_reads_a + lr_nodes_a
        if self.policy != SchedulingPolicy.COLUMN_PIPELINE and perm_nodes_a:
            for p_node in perm_nodes_a:
                p_node.emit(ctx)

        if self.policy != SchedulingPolicy.COLUMN_PIPELINE and vmcnt_wait is not None:
            ctx.s_waitcnt(vmcnt=vmcnt_wait)
            vmcnt_wait = None

        if self.policy == SchedulingPolicy.ROUNDROBIN:
            # Original legacy round-robin interleaving
            mfma_iter = iter(mfma_nodes)
            lr_a_iter = iter(lr_nodes_a)
            lr_b_iter = iter(lr_nodes_b)
            gl_iter = iter(gl_nodes)
            lw_iter = iter(lw_nodes)
            reload_iter = iter(reload_nodes)

            from itertools import zip_longest
            for mfma_node, lr_a_node, lr_b_node, gl_node, lw_node, reload_node in zip_longest(
                mfma_iter, lr_a_iter, lr_b_iter, gl_iter, lw_iter, reload_iter
            ):
                for node in (lr_a_node, lr_b_node, gl_node, lw_node, reload_node):
                    if node:
                        tracker.check_and_emit_wait_for_uses(ctx, node)
                        node.emit(ctx)
                        tracker.record_issue(node)
                if mfma_node:
                    tracker.check_and_emit_wait_for_uses(ctx, mfma_node)
                    mfma_node.emit(ctx)
                    tracker.record_issue(mfma_node)

        elif self.policy == SchedulingPolicy.INTERLEAVED:
            # Latency-hiding interleaved schedule:
            # 1. Issue all independent memory loads early (LDS reads, VMEM loads)
            for node in lr_nodes_a + lr_nodes_b + gl_nodes + reload_nodes:
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)

            # 2. Batched wait for MFMA compute inputs
            # 3. Issue MFMA compute for current step (hides LDS read latency)
            mfma_waited = False
            for node in mfma_nodes:
                if not mfma_waited:
                    tracker.wait_all_reads_for_nodes(ctx, mfma_nodes)
                    mfma_waited = True
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)

            # 4. Issue LDS writes if scheduled in this step
            for node in lw_nodes:
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)

        elif self.policy == SchedulingPolicy.DAG_PIPELINE:
            # Dependency DAG + critical path priority list scheduling
            all_nodes: List[InstructionNode] = lr_nodes_a + lr_nodes_b + gl_nodes + mfma_nodes + lw_nodes + reload_nodes
            if not all_nodes:
                return

            self.build_dag(all_nodes)

            in_degrees = {node: len(node.predecessors) for node in all_nodes}
            ready_nodes = [node for node in all_nodes if in_degrees[node] == 0]

            mfma_waited = False
            while ready_nodes:
                # Priority: higher critical-path priority first
                ready_nodes.sort(
                    key=lambda n: (
                        n.priority,
                        3 if n.inst_type == InstType.LDS_READ else (2 if n.inst_type == InstType.VMEM_LOAD else (1 if n.inst_type == InstType.MFMA_COMPUTE else 0)),
                    ),
                    reverse=True,
                )
                node = ready_nodes.pop(0)

                if node.inst_type == InstType.MFMA_COMPUTE and not mfma_waited:
                    tracker.wait_all_reads_for_nodes(ctx, mfma_nodes)
                    mfma_waited = True

                # Emit with latency-aware scoreboard waitcnt checking
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)

                for succ in node.successors:
                    in_degrees[succ] -= 1
                    if in_degrees[succ] == 0:
                        ready_nodes.append(succ)

        elif self.policy == SchedulingPolicy.COLUMN_PIPELINE:
            # Fine-grained per-column pipelining:
            # Break mfma_nodes into columns based on wave_tiling (wt0 x wt1).
            # In GEMM loop, MFMAs are generated column-major (j outer 0..wt1-1, i inner 0..wt0-1).
            wt0 = self.wave_tiling[0] if self.wave_tiling and len(self.wave_tiling) >= 1 else 1
            wt1 = self.wave_tiling[1] if self.wave_tiling and len(self.wave_tiling) >= 2 else 1
            if len(mfma_nodes) > 0 and len(mfma_nodes) % wt0 == 0:
                num_cols = len(mfma_nodes) // wt0
            else:
                num_cols = max(1, wt1)
                wt0 = max(1, len(mfma_nodes) // num_cols)

            mfma_cols = [
                mfma_nodes[c * wt0 : (c + 1) * wt0]
                for c in range(num_cols)
            ]

            # Evenly distribute LDS reads across columns to prevent LDS arbiter contention
            all_reads = lr_nodes_a + lr_nodes_b
            col_reads: List[List[InstructionNode]] = [[] for _ in range(num_cols)]
            if col_premise_reads_a:
                col_reads[0].extend(col_premise_reads_a)
            if col_premise_reads:
                for idx, r in enumerate(col_premise_reads):
                    target_col = min(idx, num_cols - 1)
                    col_reads[target_col].append(r)
            for idx, r in enumerate(all_reads):
                col_reads[idx % num_cols].append(r)

            # Distribute global memory loads smoothly across columns (e.g. Cols 0, 2, 4, 6):
            col_gl_pre: List[List[InstructionNode]] = [[] for _ in range(num_cols)]
            col_gl_post: List[List[InstructionNode]] = [[] for _ in range(num_cols)]
            n_gl = len(gl_nodes)
            for idx, gl in enumerate(gl_nodes):
                target_col = (idx * (num_cols - 1) // (n_gl - 1)) if n_gl > 1 else (num_cols // 2)
                if getattr(gl, "is_post_mfma", False):
                    col_gl_post[target_col].append(gl)
                else:
                    col_gl_pre[target_col].append(gl)

            # Distribute LDS writes and reloads across columns:
            col_lw: List[List[InstructionNode]] = [[] for _ in range(num_cols)]
            col_reload: List[List[InstructionNode]] = [[] for _ in range(num_cols)]
            per_col_vmcnt: Dict[int, int] = {}
            start_lw_col = 0

            n_reload = len(reload_nodes)
            is_split_b32 = (
                lw_nodes
                and reload_nodes
                and len(lw_nodes) == 4 * n_reload
                and num_cols >= n_reload
            )
            is_split_b64 = (
                lw_nodes
                and reload_nodes
                and len(lw_nodes) == 2 * n_reload
                and num_cols >= n_reload
            )
            is_1to1 = (
                lw_nodes
                and reload_nodes
                and len(lw_nodes) == n_reload
                and num_cols >= len(lw_nodes)
            )

            if is_split_b32 or is_split_b64:
                # Fine-grained pipelined issue with 4x ds_write_b32 or 2x ds_write_b64 per reload:
                # Distribute write groups & reloads evenly across columns.
                col_stride = num_cols // n_reload
                writes_per_group = 4 if is_split_b32 else 2
                for g in range(n_reload):
                    c = g * col_stride
                    group_writes = [node for node in lw_nodes if getattr(node, "group_idx", None) == g]
                    if not group_writes:
                        group_writes = lw_nodes[g * writes_per_group : (g + 1) * writes_per_group]
                    col_lw[c].extend(group_writes)
                    col_reload[c].append(reload_nodes[g])
                if vmcnt_wait is not None:
                    per_col_vmcnt[0] = vmcnt_wait
                vmcnt_wait = None
            elif is_1to1:
                # Fine-grained pipelined issue:
                # Place ds_writes in early columns (0..N-1) and reloads in later columns
                # when enough columns exist, hiding LDS write latency before s_barrier.
                if num_cols >= 2 * len(lw_nodes):
                    for idx in range(len(lw_nodes)):
                        col_lw[idx].append(lw_nodes[idx])
                        col_reload[len(lw_nodes) + idx].append(reload_nodes[idx])
                else:
                    col_stride = num_cols // len(lw_nodes)
                    for idx in range(len(lw_nodes)):
                        c = idx * col_stride
                        col_lw[c].append(lw_nodes[idx])
                        col_reload[c].append(reload_nodes[idx])
                if vmcnt_wait is not None:
                    per_col_vmcnt[0] = vmcnt_wait
                vmcnt_wait = None
            else:
                num_lw_cols = max(1, num_cols // 2) if (num_cols >= 4 and lw_nodes) else num_cols
                for idx, lw in enumerate(lw_nodes):
                    target_col = idx % num_lw_cols
                    col_lw[target_col].append(lw)

                # Distribute reload VMEM loads smoothly across columns to decouple from ds_write and prevent TA FIFO saturation
                if reload_nodes:
                    if num_cols >= num_lw_cols + n_reload:
                        for idx, rn in enumerate(reload_nodes):
                            target_col = num_lw_cols + idx
                            col_reload[target_col].append(rn)
                    elif num_cols > num_lw_cols:
                        for idx, rn in enumerate(reload_nodes):
                            target_col = num_lw_cols + (idx % (num_cols - num_lw_cols))
                            col_reload[target_col].append(rn)
                    else:
                        for idx, rn in enumerate(reload_nodes):
                            target_col = idx % num_cols
                            col_reload[target_col].append(rn)

            # Issue column by column with fine-grained intra-column interleaving:
            for c in range(num_cols):
                # Optimize waitcnt: Batch wait for all step's LDS read inputs at column 0
                # Combine vmcnt and lgkmcnt into a single s_waitcnt if both are pending at the same column.
                c_vmcnt = per_col_vmcnt.get(c, vmcnt_wait if c == start_lw_col else None)
                if c == start_lw_col and vmcnt_wait is not None:
                    vmcnt_wait = None

                c_lgkmcnt = None
                if lw_nodes:
                    if c == 0 and mfma_cols[c]:
                        all_step_mfmas = [m for col in mfma_cols for m in col]
                        c_lgkmcnt = tracker.get_needed_lgkm_wait(all_step_mfmas)
                elif mfma_cols[c] and (c % 4 == 0):
                    batch_mfmas = [m for col in mfma_cols[c : min(c + 4, num_cols)] for m in col]
                    c_lgkmcnt = tracker.get_needed_lgkm_wait(batch_mfmas)

                if c_vmcnt is not None or c_lgkmcnt is not None:
                    tracker.emit_combined_waitcnt(ctx, vmcnt=c_vmcnt, lgkmcnt=c_lgkmcnt)

                mem_ops_pre = col_reads[c] + col_gl_pre[c]
                mem_ops_post = col_gl_post[c]
                num_mfmas = len(mfma_cols[c])
                if num_mfmas > 0:
                    ops_per_mfma_pre = [[] for _ in range(num_mfmas)]
                    for idx, op in enumerate(mem_ops_pre):
                        slot = (idx * num_mfmas) // len(mem_ops_pre) if len(mem_ops_pre) > 1 else (idx % num_mfmas)
                        ops_per_mfma_pre[slot].append(op)

                    if len(col_lw[c]) == 2 and getattr(col_lw[c][0], "dword_idx", None) is not None:
                        # 2x ds_write_b64 scheduled across MFMAs: d=0 at slot 0, d=1 at slot (num_mfmas // 2)
                        writes_sorted = sorted(col_lw[c], key=lambda x: getattr(x, "dword_idx", 0))
                        for d, w_node in enumerate(writes_sorted):
                            mfma_slot = min(d * (num_mfmas // 2), num_mfmas - 1)
                            ops_per_mfma_pre[mfma_slot].append(w_node)

                        if col_reload[c]:
                            # In-place reload placed after the 2nd ds_write_b64 (e.g. slot 6 in an 8-MFMA col)
                            reload_slot = min((num_mfmas // 2) + 2, num_mfmas - 1) if num_mfmas >= 6 else (num_mfmas - 1)
                            for rn in col_reload[c]:
                                ops_per_mfma_pre[reload_slot].append(rn)
                    elif len(col_lw[c]) == 4 and getattr(col_lw[c][0], "dword_idx", None) is not None:
                        # 4x ds_write_b32 scheduled across MFMAs 0, 2, 4, 6
                        writes_sorted = sorted(col_lw[c], key=lambda x: getattr(x, "dword_idx", 0))
                        for d, w_node in enumerate(writes_sorted):
                            mfma_slot = min(d * (num_mfmas // 4), num_mfmas - 1)
                            ops_per_mfma_pre[mfma_slot].append(w_node)

                        if col_reload[c]:
                            # In-place reload placed after the 4th ds_write_b32
                            reload_slot = min(6 + 1, num_mfmas - 1) if num_mfmas >= 8 else (num_mfmas - 1)
                            for rn in col_reload[c]:
                                ops_per_mfma_pre[reload_slot].append(rn)
                    else:
                        for idx, op in enumerate(col_lw[c]):
                            ops_per_mfma_pre[idx % num_mfmas].append(op)
                        if col_reload[c]:
                            mid_slot = max(1, num_mfmas // 2)
                            for rn in col_reload[c]:
                                ops_per_mfma_pre[mid_slot].append(rn)

                    if c == 0 and perm_nodes_a:
                        for p, p_node in enumerate(perm_nodes_a):
                            mfma_idx = min(2 * p, num_mfmas - 1)
                            ops_per_mfma_pre[mfma_idx].insert(0, p_node)

                    ops_per_mfma_post = [[] for _ in range(num_mfmas)]
                    for idx, op in enumerate(mem_ops_post):
                        ops_per_mfma_post[idx % num_mfmas].append(op)

                    for i, mfma_node in enumerate(mfma_cols[c]):
                        for op in ops_per_mfma_pre[i]:
                            tracker.check_and_emit_wait_for_uses(ctx, op)
                            op.emit(ctx)
                            tracker.record_issue(op)
                        tracker.check_and_emit_wait_for_uses(ctx, mfma_node)
                        mfma_node.emit(ctx)
                        tracker.record_issue(mfma_node)
                        for op in ops_per_mfma_post[i]:
                            tracker.check_and_emit_wait_for_uses(ctx, op)
                            op.emit(ctx)
                            tracker.record_issue(op)
                else:
                    for node in mem_ops_pre + col_lw[c] + col_reload[c] + mem_ops_post:
                        tracker.check_and_emit_wait_for_uses(ctx, node)
                        node.emit(ctx)
                        tracker.record_issue(node)
                    if mfma_cols[c]:
                        tracker.wait_all_reads_for_nodes(ctx, mfma_cols[c])
                    for node in mfma_cols[c]:
                        tracker.check_and_emit_wait_for_uses(ctx, node)
                        node.emit(ctx)
                        tracker.record_issue(node)

            if vmcnt_wait is not None:
                ctx.s_waitcnt(vmcnt=vmcnt_wait)
                tracker.record_waitcnt(vmcnt=vmcnt_wait)
                vmcnt_wait = None

        elif self.policy == SchedulingPolicy.EARLY_ISSUE:
            # Issue all memory loads early to maximize flight cycles
            for node in lr_nodes_a + lr_nodes_b + gl_nodes + reload_nodes:
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)

            for node in mfma_nodes:
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)

            for node in lw_nodes:
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)

        else:  # SEQUENTIAL
            for node in lr_nodes_a + lr_nodes_b + mfma_nodes + gl_nodes + lw_nodes:
                tracker.check_and_emit_wait_for_uses(ctx, node)
                node.emit(ctx)
                tracker.record_issue(node)
