from __future__ import annotations
from typing import Optional, List, Tuple, Dict, Any
from enum import IntEnum
import math
from generator.isa import MAX_LDS_NUM_BYTES

class DataType(IntEnum):
    FP32 = 0
    FP16 = 1
    BF16 = 2
    INT8 = 3
    FP8 = 4
    BF8 = 5
    TF32 = 6
    INT32 = 7


def datatype_size(dtype: DataType):
    if dtype in (DataType.FP32, DataType.TF32, DataType.INT32):
        return 4
    elif dtype in (DataType.FP16, DataType.BF16):
        return 2
    elif dtype in (DataType.INT8, DataType.FP8, DataType.BF8):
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
        activation: str = "none",
    ):
        act = (activation or "none").lower()
        assert act in ("none", "relu", "silu", "gelu"), f"Unsupported activation: {activation}"
        self.activation = act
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
        if self.a_type in (DataType.INT8, DataType.FP8, DataType.BF8) and self.mfma[3] >= 16:
            return 8, 8
        if self.a_type in (DataType.FP16, DataType.BF16) and self.mfma[3] >= 8:
            return 4, 4
        if self.a_type == DataType.TF32 and self.mfma[3] >= 4:
            return 2, 2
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
                    t_col = (wt // self.mfma[0]) * self.num_elements_per_ds_read[0]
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
            DataType.FP8: "fp8",
            DataType.BF8: "bf8",
            DataType.TF32: "tf32",
        }
        pa = type_prefixes.get(self.a_type, "custom")
        pb = type_prefixes.get(self.b_type, "custom")
        gemm_type = f"{pa}gemm" if self.a_type == self.b_type else f"{pa}_{pb}_gemm"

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
        out_str = (
            "_out_fp16"
            if self.cd_type == DataType.FP16
            else (
                "_out_bf16"
                if self.cd_type == DataType.BF16
                else ("_out_i32" if self.cd_type == DataType.INT32 else "")
            )
        )
        act = getattr(self, "activation", "none")
        act_str = f"_{act}" if act != "none" else ""

        return f"{gemm_type}_{layout_str}_{tile_str}_{wg_str}_{wt_str}_{mfma_str}_{buf_str}_{vs_str}{wgm_str}{wgmxcc_str}{dtva_str}{su_str}{out_str}{act_str}"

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
            "activation": getattr(self, "activation", "none"),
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
        self.activation = d.get("activation", "none").lower()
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
                    t_row = (wt // self.mfma[1]) * self.num_elements_per_ds_read[1]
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
