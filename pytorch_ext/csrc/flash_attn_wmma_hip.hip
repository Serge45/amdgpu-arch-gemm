#include <torch/extension.h>
#include <ATen/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_bfloat16.h>

#include "arch_traits.cuh"

#if AMDGPU_ARCH_HAS_FP8_WMMA

namespace {

using Bf16Frag = short __attribute__((ext_vector_type(8)));
using F32Frag = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int input_k(int element, int lane_group) {
    return (element / 4) * 8 + (element % 4) + lane_group * 4;
}

__device__ __forceinline__ uint16_t as_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

__device__ __forceinline__ Bf16Frag load_fragment(const uint16_t* row, int group) {
    Bf16Frag operand;
    #pragma unroll
    for (int i = 0; i < 8; ++i) operand[i] = row[input_k(i, group)];
    return operand;
}

template <int Control>
__device__ __forceinline__ float move_dpp(float value) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(value), Control, 15, 15, false));
}

template <bool Max>
__device__ __forceinline__ float row_reduce(float value) {
    // Swap lanes in pairs, then quarters, then the halves of each 16-lane row.
    if constexpr (Max) {
        value = fmaxf(value, move_dpp<0xb1>(value));
        value = fmaxf(value, move_dpp<0x4e>(value));
        value = fmaxf(value, move_dpp<0x141>(value));
        return fmaxf(value, move_dpp<0x140>(value));
    } else {
        value += move_dpp<0xb1>(value);
        value += move_dpp<0x4e>(value);
        value += move_dpp<0x141>(value);
        return value + move_dpp<0x140>(value);
    }
}

struct PrefillView {
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    int64_t q_batch, q_head, q_token;
    int64_t k_batch, k_head, k_token;
    int64_t v_batch, v_head, v_token;
    int q_heads, kv_heads, q_len, kv_len, q_offset, window;
    float scale, softcap;
    bool causal, aligned_values;
};

template <int D, int KT>
__global__ __launch_bounds__(32) void wmma_prefill(PrefillView view, uint16_t* out) {
    constexpr int Q = 16;
    constexpr int K = KT * 16;
    constexpr int D_TILE = D / 16;
    const int lane = threadIdx.x;
    const int col = lane % 16;
    const int group = lane / 16;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int kv_head = head / (view.q_heads / view.kv_heads);
    const int q_first = blockIdx.x * Q;
    const int q_token = q_first + col;
    const uint16_t* q = view.q + batch * view.q_batch + head * view.q_head;
    const uint16_t* k = view.k + batch * view.k_batch + kv_head * view.k_head;
    const uint16_t* v = view.v + batch * view.v_batch + kv_head * view.v_head;

    Bf16Frag query[D_TILE];
    #pragma unroll
    for (int d = 0; d < D_TILE; ++d) {
        query[d] = q_token < view.q_len ? load_fragment(q + q_token * view.q_token + d * 16, group)
                                        : Bf16Frag{};
    }
    F32Frag acc[D_TILE] = {};
    F32Frag running_max, running_sum = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) running_max[i] = -INFINITY;

    // Padding separates neighboring row starts in LDS.
    __shared__ uint32_t probability[Q][K + 4];
    const int first_key = view.window > 0 ? max(0, q_first + view.q_offset - view.window + 1) : 0;
    const int last_key = view.causal ? min(view.kv_len, q_first + Q + view.q_offset) : view.kv_len;
    constexpr float log2e = 1.4426950408889634f;
    const float scale_log2 = view.scale * log2e;

    for (int key_tile = (first_key / K) * K; key_tile < last_key; key_tile += K) {
        const int first_query_pos = q_first + view.q_offset;
        const bool full_tile = q_first + Q <= view.q_len && key_tile + K <= view.kv_len &&
            (!view.causal || key_tile + K - 1 <= first_query_pos) &&
            (view.window == 0 || key_tile >= first_query_pos + Q - view.window);
        F32Frag score[KT] = {};
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            const int key_token = key_tile + kt * 16 + col;
            #pragma unroll
            for (int d = 0; d < D_TILE; ++d) {
                const auto key = key_token < view.kv_len
                    ? load_fragment(k + key_token * view.k_token + d * 16, group) : Bf16Frag{};
                score[kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(query[d], key, score[kt]);
            }
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = group * 8 + i;
            const int q_abs = q_first + row + view.q_offset;
            float tile_max = -INFINITY;
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                const int key_token = key_tile + kt * 16 + col;
                float s = view.softcap > 0
                    ? (view.softcap * log2e) * tanhf(score[kt][i] * (view.scale / view.softcap))
                    : score[kt][i] * scale_log2;
                if (!full_tile) {
                    const bool valid = key_token < view.kv_len && q_first + row < view.q_len &&
                        (!view.causal || key_token <= q_abs) &&
                        (view.window <= 0 || key_token >= q_abs - view.window + 1);
                    if (!valid) s = -INFINITY;
                }
                score[kt][i] = s;
                tile_max = fmaxf(tile_max, s);
            }
            const float next = fmaxf(running_max[i], row_reduce<true>(tile_max));
            const float previous = running_sum[i] > 0 ? exp2f(running_max[i] - next) : 0.0f;
            float tile_sum = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                const float p = score[kt][i] == -INFINITY ? 0.0f : exp2f(score[kt][i] - next);
                const uint16_t hi = as_bf16(p);
                const float rounded = __uint_as_float(static_cast<uint32_t>(hi) << 16);
                const uint32_t lo = as_bf16(p - rounded);
                probability[row][kt * 16 + col] = hi | (lo << 16);
                tile_sum += p;
            }
            running_sum[i] = fmaf(running_sum[i], previous, row_reduce<false>(tile_sum));
            running_max[i] = next;
            #pragma unroll
            for (int d = 0; d < D_TILE; ++d) acc[d][i] *= previous;
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            Bf16Frag prob, correction;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto packed = probability[col][kt * 16 + input_k(i, group)];
                prob[i] = packed & 0xffff;
                correction[i] = packed >> 16;
            }
            const int value_tile = key_tile + kt * 16;
            #pragma unroll
            for (int d = 0; d < D_TILE; ++d) {
                Bf16Frag val;
                if (view.aligned_values && value_tile + 16 <= view.kv_len) {
                    // A transpose load reads eight consecutive V columns per lane.
                    const int token = value_tile + (lane & 3) + (lane & 4) * 2 + (lane >> 4) * 4;
                    const uint16_t* addr = v + token * view.v_token + d * 16 + (lane & 8);
                    using GlobalFragment = Bf16Frag __attribute__((address_space(1)));
                    val = __builtin_amdgcn_global_load_tr_b128_v8i16((GlobalFragment*)addr);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int token = value_tile + input_k(i, group);
                        val[i] = token < view.kv_len ? v[token * view.v_token + d * 16 + col] : 0;
                    }
                }
                acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(prob, val, acc[d]);
                acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(correction, val, acc[d]);
            }
        }
        __syncthreads();
    }

    uint16_t* dst = out + (static_cast<int64_t>(batch) * view.q_heads + head) * view.q_len * D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = q_first + 8 * group + i;
        if (row < view.q_len) {
            const float inv = running_sum[i] > 0 ? 1.0f / running_sum[i] : 0;
            #pragma unroll
            for (int d = 0; d < D_TILE; ++d) dst[row * D + d * 16 + col] = as_bf16(acc[d][i] * inv);
        }
    }
}

at::Tensor flash_prefill(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    bool causal, int64_t window, int64_t q_offset, double softcap, double scale
) {
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device() &&
                q.scalar_type() == at::kBFloat16 && k.scalar_type() == q.scalar_type() &&
                v.scalar_type() == q.scalar_type(), "expected BF16 Q, K and V on one ROCm device");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.sizes() == k.sizes() &&
                q.size(0) == k.size(0) && q.size(0) > 0 && q.size(1) > 0 && k.size(1) > 0 &&
                q.size(1) % k.size(1) == 0 && k.size(2) > 0 && q.size(2) > 0 &&
                q.size(3) == k.size(3) && q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                "invalid [B,H,S,D] attention operands");
    const int64_t d = q.size(3);
    TORCH_CHECK((d == 64 || d == 128 || d == 256) && window >= 0 && q_offset >= 0 &&
                q_offset <= INT_MAX - q.size(2) - 16 && k.size(2) <= INT_MAX - 64 &&
                window <= INT_MAX && scale >= 0 && softcap >= 0, "unsupported attention configuration");
    const at::DeviceGuard guard(q.device());
    const PrefillView view{
        static_cast<const uint16_t*>(q.data_ptr()), static_cast<const uint16_t*>(k.data_ptr()),
        static_cast<const uint16_t*>(v.data_ptr()), q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        static_cast<int>(q.size(1)), static_cast<int>(k.size(1)), static_cast<int>(q.size(2)),
        static_cast<int>(k.size(2)), static_cast<int>(q_offset), static_cast<int>(window),
        static_cast<float>(scale ? scale : 1.0 / std::sqrt(d)), static_cast<float>(softcap), causal,
        reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0 &&
            v.stride(0) % 8 == 0 && v.stride(1) % 8 == 0 && v.stride(2) % 8 == 0
    };
    auto fn = d == 64 ? wmma_prefill<64, 4> : d == 128 ? wmma_prefill<128, 4> : wmma_prefill<256, 2>;
    auto out = at::empty(q.sizes(), q.options());
    auto stream = c10::hip::getCurrentHIPStream(q.get_device()).stream();
    hipLaunchKernelGGL(fn, dim3((q.size(2) + 15) / 16, q.size(1), q.size(0)), dim3(32), 0, stream,
                       view, static_cast<uint16_t*>(out.data_ptr()));
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, hipGetErrorString(error));
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(amdgpu_arch_fused, m) {
    m.def("flash_prefill(Tensor q, Tensor k, Tensor v, bool causal, int window, int q_offset, float softcap, float scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(amdgpu_arch_fused, CUDA, m) {
    m.impl("flash_prefill", &flash_prefill);
}

#endif
