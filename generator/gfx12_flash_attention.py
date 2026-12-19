"""Native Wave32 BF16 FlashAttention-2 prefill with FP32 output."""

from dataclasses import dataclass
from functools import lru_cache
import math
import struct

from generator.config import get_magic_u32
from generator.generator import generate_kernel_assembly
from generator.isa import FunctionArgument, FunctionMeta, GpuContext, Sgpr, SgprRange, Vgpr, VgprRange, WorkgroupId
from generator.target_spec import GFX1201, TargetSpec


def _f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@dataclass(frozen=True)
class Gfx12FlashAttention:
    head_dim: int
    q_len: int
    kv_len: int
    group_size: int
    causal: bool = False
    window_size: int = 0
    causal_offset: int = 0
    softcap: float = 0.0
    scale: float = 0.0
    key_tiles: int = 2

    def __post_init__(self):
        if self.head_dim not in (64, 128) or self.key_tiles not in (1, 2, 4):
            raise ValueError("gfx12 FA2 requires head_dim 64 or 128 and 1, 2, or 4 key tiles")
        if min(self.q_len, self.kv_len, self.group_size) <= 0:
            raise ValueError("sequence lengths and GQA group size must be positive")
        if not 0 <= self.window_size < 2**30 or not 0 <= self.causal_offset < 2**30:
            raise ValueError("invalid attention window or causal offset")
        if not all(math.isfinite(x) and x >= 0 for x in (self.softcap, self.scale)):
            raise ValueError("softcap and scale must be finite and nonnegative")

    @property
    def name(self):
        return f"gfx12_fa2_d{self.head_dim}_k{self.key_tiles}"

    @property
    def q_padded(self):
        return (self.q_len + 15) // 16 * 16

    @property
    def kv_padded(self):
        tile = 16 * self.key_tiles
        return (self.kv_len + tile - 1) // tile * tile

    @lru_cache(maxsize=128)
    def assembly(self, target: TargetSpec = GFX1201):
        if target.isa_dialect != "gfx12":
            raise ValueError("gfx12 FA2 requires a gfx12 target")
        c = GpuContext(target)
        d = self.head_dim
        d_tiles = d // 16
        tile = 16 * self.key_tiles
        row_bytes = (tile + 4) * 4
        lds_bank = 1 << (16 * row_bytes - 1).bit_length()
        args = [FunctionArgument("global_buffer", p, None, 8) for p in ("q", "k", "v", "out")]
        meta = FunctionMeta(self.name, args, target)
        meta.workgroup_size = 32
        meta.workgroup_id_dims = 2
        meta.group_segment_fixed_size = 2 * lds_bank

        next_vgpr = 1

        def regs(size=1):
            nonlocal next_vgpr
            start = next_vgpr
            next_vgpr += size
            return Vgpr(start) if size == 1 else VgprRange(start, size)

        def inst(text):
            c.instructions.append([lambda: text])

        def add(dst, lhs, rhs):
            c.v_add_u32(dst, lhs, rhs)

        def mul(dst, src, immediate):
            c.v_mul_lo_u32(dst, src, immediate)

        def reduce(reg, op):
            for mode in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror"):
                inst(f"v_{op}_f32_dpp {reg}, {reg}, {reg} {mode} row_mask:0xf bank_mask:0xf bound_ctrl:0")

        def round_bf16(dst, src, scratch):
            inst(f"v_bfe_u32 {scratch}, {src}, 16, 1")
            inst(f"v_add3_u32 {scratch}, {src}, {scratch}, 0x7fff")
            c.v_and_b32(dst, 0xFFFF0000, scratch)

        lane = Vgpr(0)
        col, group, half_row, qrow, kcol = [regs() for _ in range(5)]
        query_addr, key_addr, value_addr, out_addr = [regs() for _ in range(4)]
        lds_read, lds_write, lds_read_base, lds_write_base = [regs() for _ in range(4)]
        value_lane, value_cols = regs(), regs()
        scratch = [regs() for _ in range(8)]
        total = [regs() for _ in range(8)]
        maxima = [regs() for _ in range(8)]
        query = [regs(4) for _ in range(d_tiles)]
        kv = [regs(4) for _ in range(d_tiles)]
        scores = [regs(8) for _ in range(self.key_tiles)]
        acc = [regs(8) for _ in range(d_tiles)]
        packed_lo, packed_hi = regs(4), regs(4)
        prob, error = regs(4), regs(4)

        q_ptr, k_ptr, v_ptr, out_ptr = (SgprRange(i, 2) for i in (8, 10, 12, 14))
        q_first, q_head, kv_head, byte_q, byte_kv, byte_out = (Sgpr(i) for i in range(16, 22))
        key_first, key_limit, query_pos, scale_mul, cap_mul = (Sgpr(i) for i in range(22, 27))
        neg_inf, min_max, neg_two_log2e, tmp_s = (Sgpr(i) for i in range(27, 31))
        exponent_scale = Sgpr(31)
        c.s_load_b128(SgprRange(8, 4), SgprRange(0, 2))
        c.s_load_b128(SgprRange(12, 4), SgprRange(0, 2), 16)
        c.s_mov_b32(q_first, WorkgroupId.X)
        c.s_mov_b32(q_head, WorkgroupId.Y)
        c.s_lshl_b32(q_first, q_first, 4)
        if self.group_size == 1:
            c.s_mov_b32(kv_head, q_head)
        elif self.group_size & (self.group_size - 1) == 0:
            c.s_lshr_b32(kv_head, q_head, self.group_size.bit_length() - 1)
        else:
            c.s_mul_hi_u32(kv_head, q_head, get_magic_u32(self.group_size))
        c.s_mul_i32(byte_q, q_head, self.q_padded * d * 2)
        c.s_mul_i32(byte_kv, kv_head, self.kv_padded * d * 2)
        c.s_mul_i32(byte_out, q_head, self.q_padded * d * 4)
        c.s_add_i32(query_pos, q_first, self.causal_offset)
        c.s_mov_b32(key_first, 0)
        c.s_mov_b32(key_limit, self.kv_len)
        if self.window_size:
            c.s_add_i32(key_first, query_pos, 1 - self.window_size)
            inst(f"s_max_i32 {key_first}, {key_first}, 0")
            c.s_and_b32(key_first, key_first, -tile)
        if self.causal:
            c.s_add_i32(tmp_s, query_pos, 16)
            inst(f"s_min_u32 {key_limit}, {key_limit}, {tmp_s}")

        log2e = math.log2(math.e)
        scale = self.scale or d**-0.5
        # Center the scores before applying the scale. Rounding each large
        # scaled logit first can erase the difference between near-tied keys.
        c.s_mov_b32(exponent_scale, _f32_bits(log2e if self.softcap else scale * log2e))
        if self.softcap:
            c.s_mov_b32(scale_mul, _f32_bits(scale / self.softcap))
            c.s_mov_b32(cap_mul, _f32_bits(self.softcap))
            c.s_mov_b32(neg_two_log2e, _f32_bits(-2 * log2e))
        c.s_mov_b32(neg_inf, _f32_bits(float("-inf")))
        c.s_mov_b32(min_max, _f32_bits(-3e38))

        c.v_and_b32(col, 15, lane)
        c.v_lshrrev_b32(group, 4, lane)
        c.v_lshlrev_b32(half_row, 3, group)
        add(qrow, query_pos, half_row)
        add(query_addr, q_first, col)
        mul(query_addr, query_addr, d * 2)
        add(query_addr, byte_q, query_addr)
        c.v_lshlrev_b32(scratch[0], 3, group)
        add(query_addr, scratch[0], query_addr)
        c.s_wait_kmcnt(0)
        for i, frag in enumerate(query):
            a, b = frag.split(2)
            c.global_load_b64(a, query_addr, i * 32, q_ptr)
            c.global_load_b64(b, query_addr, i * 32 + 16, q_ptr)

        # A transpose load takes eight consecutive features from each lane
        # and returns one 16x16 V fragment arranged for the WMMA B operand.
        c.v_and_b32(value_lane, 3, lane)
        c.v_and_b32(scratch[0], 4, lane)
        c.v_lshlrev_b32(scratch[0], 1, scratch[0])
        add(value_lane, scratch[0], value_lane)
        c.v_lshlrev_b32(scratch[0], 2, group)
        add(value_lane, scratch[0], value_lane)
        c.v_and_b32(value_cols, 8, lane)
        c.v_lshlrev_b32(value_cols, 1, value_cols)

        mul(lds_read_base, col, row_bytes)
        c.v_lshlrev_b32(scratch[0], 4, group)
        add(lds_read_base, scratch[0], lds_read_base)
        mul(lds_write_base, half_row, row_bytes)
        c.v_lshlrev_b32(scratch[0], 2, col)
        add(lds_write_base, scratch[0], lds_write_base)
        c.v_mov_b32(lds_read, lds_read_base)
        c.v_mov_b32(lds_write, lds_write_base)
        for reg in maxima:
            c.v_mov_b32(reg, min_max)
        for reg in [*total, *(r for fragment in acc for r in fragment.split())]:
            c.v_mov_b32(reg, 0)

        def load_values(kt):
            for i, frag in enumerate(kv):
                inst(f"global_load_tr_b128 {frag}, {value_addr}, {v_ptr} offset:{kt * 16 * d * 2 + i * 32}")

        c.s_cmp_lt_u32(key_first, key_limit)
        c.s_cbranch_scc0(f"{self.name}_finish")
        c.label(f"{self.name}_keys")
        add(kcol, key_first, col)
        mul(key_addr, kcol, d * 2)
        add(key_addr, byte_kv, key_addr)
        c.v_lshlrev_b32(scratch[0], 3, group)
        add(key_addr, scratch[0], key_addr)
        for kt, score in enumerate(scores):
            for reg in score.split():
                c.v_mov_b32(reg, 0)
            for i, frag in enumerate(kv):
                a, b = frag.split(2)
                offset = kt * 16 * d * 2 + i * 32
                c.global_load_b64(a, key_addr, offset, k_ptr)
                c.global_load_b64(b, key_addr, offset + 16, k_ptr)
            c.s_wait_loadcnt(0)
            for q, k in zip(query, kv):
                c.v_wmma_f32_16x16x16_bf16(score, q, k, score)

        add(value_addr, key_first, value_lane)
        mul(value_addr, value_addr, d * 2)
        add(value_addr, byte_kv, value_addr)
        add(value_addr, value_cols, value_addr)
        load_values(0)

        for i in range(8):
            row = [score.split()[i] for score in scores]
            maximum, normalizer, prev, key_pos, limit, t0, t1, t2 = scratch
            c.v_mov_b32(maximum, min_max)
            for kt, score in enumerate(row):
                if self.softcap:
                    c.v_mul_f32(score, scale_mul, score)
                    c.v_and_b32(t0, 0x7FFFFFFF, score)
                    c.v_mul_f32(t0, neg_two_log2e, t0)
                    c.v_exp_f32(t0, t0)
                    c.v_add_f32(t1, 1.0, t0)
                    c.v_rcp_f32(t1, t1)
                    c.v_sub_f32(t0, 1.0, t0)
                    c.v_mul_f32(t0, t1, t0)
                    c.v_and_b32(t1, 0x80000000, score)
                    c.v_or_b32(t0, t1, t0)
                    c.v_mul_f32(score, cap_mul, t0)
                add(key_pos, kt * 16, kcol)
                if self.kv_len % tile:
                    c.s_mov_b32(tmp_s, self.kv_len - 1)
                    inst(f"v_cmp_gt_i32 vcc_lo, {key_pos}, {tmp_s}")
                    inst(f"v_cndmask_b32 {score}, {score}, {neg_inf}, vcc_lo")
                if self.causal:
                    add(limit, i, qrow)
                    inst(f"v_cmp_gt_i32 vcc_lo, {key_pos}, {limit}")
                    inst(f"v_cndmask_b32 {score}, {score}, {neg_inf}, vcc_lo")
                if self.window_size:
                    add(limit, i + 1 - self.window_size, qrow)
                    inst(f"v_cmp_lt_i32 vcc_lo, {key_pos}, {limit}")
                    inst(f"v_cndmask_b32 {score}, {score}, {neg_inf}, vcc_lo")
                c.v_max_f32(maximum, maximum, score)
            reduce(maximum, "max")
            c.v_max_f32(maximum, maximum, maxima[i])
            c.v_sub_f32(prev, maxima[i], maximum)
            c.v_mul_f32(prev, exponent_scale, prev)
            c.v_exp_f32(prev, prev)
            c.v_mov_b32(maxima[i], maximum)
            c.v_mov_b32(normalizer, 0)
            for kt, score in enumerate(row):
                c.v_sub_f32(score, score, maximum)
                c.v_mul_f32(score, exponent_scale, score)
                c.v_exp_f32(score, score)
                c.v_add_f32(normalizer, normalizer, score)
                round_bf16(t1, score, t0)
                c.v_sub_f32(t2, score, t1)
                round_bf16(t2, t2, t0)
                c.v_lshrrev_b32(t1, 16, t1)
                c.v_or_b32(t2, t1, t2)
                c.ds_store_b32(lds_write, t2, i * row_bytes + kt * 64)
            reduce(normalizer, "add")
            c.v_fma_f32(total[i], total[i], prev, normalizer)
            for frag in acc:
                reg = frag.split()[i]
                c.v_mul_f32(reg, prev, reg)

        c.s_wait_dscnt(0)
        for kt in range(self.key_tiles):
            if kt:
                load_values(kt)
            c.ds_load_b128(packed_lo, lds_read, kt * 64)
            c.ds_load_b128(packed_hi, lds_read, kt * 64 + 32)
            c.s_wait_dscnt(0)
            packed = packed_lo.split() + packed_hi.split()
            for i, (hi, lo) in enumerate(zip(prob.split(), error.split())):
                low, high = packed[2*i:2*i+2]
                c.v_perm_b32(hi, high, low, 0x05040100)
                c.v_perm_b32(lo, high, low, 0x07060302)
            c.s_wait_loadcnt(0)
            for fragment, v in zip(acc, kv):
                c.v_wmma_f32_16x16x16_bf16(fragment, prob, v, fragment)
                c.v_wmma_f32_16x16x16_bf16(fragment, error, v, fragment)
        c.v_xor_b32(lds_write, lds_bank, lds_write)
        c.v_xor_b32(lds_read, lds_bank, lds_read)
        c.s_add_i32(key_first, key_first, tile)
        c.s_cmp_lt_u32(key_first, key_limit)
        c.s_cbranch_scc1(f"{self.name}_keys")

        c.label(f"{self.name}_finish")
        add(out_addr, q_first, half_row)
        mul(out_addr, out_addr, d * 4)
        c.v_lshlrev_b32(scratch[0], 2, col)
        add(out_addr, scratch[0], out_addr)
        add(out_addr, byte_out, out_addr)
        for i, denom in enumerate(total):
            c.v_max_f32(denom, 1.0, denom)
            c.v_rcp_f32(denom, denom)
            for j, fragment in enumerate(acc):
                result = fragment.split()[i]
                c.v_mul_f32(result, denom, result)
                c.global_store_b32(out_addr, result, i * d * 4 + j * 64, out_ptr)
        c.s_wait_storecnt(0)
        c.s_endpgm()
        c.max_vgpr = max(c.max_vgpr, next_vgpr)
        return generate_kernel_assembly(c, meta)
