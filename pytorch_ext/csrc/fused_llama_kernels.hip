#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float val) {
    uint32_t u = __float_as_uint(val);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint8_t f32_to_fp8_fnuz(float val, float inv_scale) {
    float scaled = val * inv_scale;
    if (scaled > 240.0f) scaled = 240.0f;
    if (scaled < -240.0f) scaled = -240.0f;
    return static_cast<uint8_t>(__hip_cvt_float_to_fp8(scaled, __HIP_SATFINITE, __HIP_E4M3_FNUZ));
}

template <bool HAS_RESIDUAL>
__global__ void fused_rmsnorm_kernel(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t hidden_dim,
    float eps,
    float weight_offset
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + row * hidden_dim);
    uint4* res_vec = HAS_RESIDUAL ? reinterpret_cast<uint4*>(residual + row * hidden_dim) : nullptr;
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
    uint4* out_vec = reinterpret_cast<uint4*>(out + row * hidden_dim);
    const int64_t num_vec = hidden_dim >> 3;

    float sum_sq = 0.0f;
    for (int64_t idx = tid; idx < num_vec; idx += 256) {
        uint4 xv = x_vec[idx];
        uint16_t* xp = reinterpret_cast<uint16_t*>(&xv);
        if (HAS_RESIDUAL) {
            uint4 rv = res_vec[idx];
            uint16_t* rp = reinterpret_cast<uint16_t*>(&rv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = bf16_to_f32(xp[k]) + bf16_to_f32(rp[k]);
                rp[k] = f32_to_bf16(v);
                sum_sq += v * v;
            }
            res_vec[idx] = rv;
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = bf16_to_f32(xp[k]);
                sum_sq += v * v;
            }
        }
    }

    // Wave64 reduction
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor(sum_sq, offset, 64);
    }
    __shared__ float s_wave[4];
    if (lane == 0) {
        s_wave[wave] = sum_sq;
    }
    __syncthreads();

    float total_sq = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    float rstd = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

    const uint4* src_vec = HAS_RESIDUAL ? res_vec : x_vec;
    for (int64_t idx = tid; idx < num_vec; idx += 256) {
        uint4 sv = src_vec[idx];
        uint4 wv = w_vec[idx];
        uint4 ov;
        uint16_t* sp = reinterpret_cast<uint16_t*>(&sv);
        uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
        uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float y = bf16_to_f32(sp[k]) * rstd * (bf16_to_f32(wp[k]) + weight_offset);
            op[k] = f32_to_bf16(y);
        }
        out_vec[idx] = ov;
    }
}

template <bool IS_GEGLU>
__global__ void fused_swiglu_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    int64_t inter_dim
) {
    const int64_t row = blockIdx.x;
    const int64_t num_vec = inter_dim >> 3;
    const uint4* g_vec = reinterpret_cast<const uint4*>(gate_up + row * (2 * inter_dim));
    const uint4* u_vec = reinterpret_cast<const uint4*>(gate_up + row * (2 * inter_dim) + inter_dim);
    uint4* o_vec = reinterpret_cast<uint4*>(out + row * inter_dim);

    for (int64_t idx = threadIdx.x; idx < num_vec; idx += blockDim.x) {
        uint4 gv = g_vec[idx];
        uint4 uv = u_vec[idx];
        uint4 ov;
        uint16_t* gp = reinterpret_cast<uint16_t*>(&gv);
        uint16_t* up = reinterpret_cast<uint16_t*>(&uv);
        uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g = bf16_to_f32(gp[k]);
            float u = bf16_to_f32(up[k]);
            float act;
            if (IS_GEGLU) {
                act = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
            } else {
                act = g / (1.0f + __expf(-g));
            }
            op[k] = f32_to_bf16(act * u);
        }
        o_vec[idx] = ov;
    }
}

template <bool KV_FP8>
__global__ void fused_rope_kv_write_kernel(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    uint16_t* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int64_t seq_q,
    int64_t max_len,
    int64_t pos_offset,
    int64_t num_heads_q,
    int64_t num_heads_kv,
    int64_t head_dim,
    float inv_k_scale,
    float inv_v_scale,
    const uint16_t* __restrict__ qkv_bias,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    float qk_norm_eps,
    float qk_norm_weight_offset
) {
    const int64_t bs = blockIdx.x;
    const int64_t b = bs / seq_q;
    const int64_t s = bs % seq_q;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int half_d = static_cast<int>(head_dim >> 1);
    const int num_pairs = (half_d + 63) >> 6;

    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    __shared__ float s_qn[256];
    __shared__ float s_kn[256];
    const int64_t pos = pos_offset + s;
    if (tid < head_dim) {
        s_cos[tid] = cos_tab[pos * head_dim + tid];
        s_sin[tid] = sin_tab[pos * head_dim + tid];
        if (q_norm_w != nullptr) {
            s_qn[tid] = bf16_to_f32(q_norm_w[tid]) + qk_norm_weight_offset;
        }
        if (k_norm_w != nullptr) {
            s_kn[tid] = bf16_to_f32(k_norm_w[tid]) + qk_norm_weight_offset;
        }
    }
    __syncthreads();

    if (lane >= half_d) return;
    const float inv_hd = 1.0f / static_cast<float>(head_dim);

    const int64_t qkv_stride = (num_heads_q + 2 * num_heads_kv) * head_dim;
    const uint16_t* row_qkv = qkv + bs * qkv_stride;
    const int64_t total_heads = num_heads_q + num_heads_kv;

    for (int64_t h = wave; h < total_heads; h += 4) {
        if (h < num_heads_q) {
            const int64_t q_off = h * head_dim;
            const uint16_t* q_in = row_qkv + q_off;
            float x0_arr[2], x1_arr[2];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p < num_pairs) {
                    const int d0 = lane + p * 64;
                    float x0 = bf16_to_f32(q_in[d0]);
                    float x1 = bf16_to_f32(q_in[d0 + half_d]);
                    if (qkv_bias != nullptr) {
                        x0 += bf16_to_f32(qkv_bias[q_off + d0]);
                        x1 += bf16_to_f32(qkv_bias[q_off + d0 + half_d]);
                    }
                    x0_arr[p] = x0;
                    x1_arr[p] = x1;
                    ss += x0 * x0 + x1 * x1;
                }
            }
            float inv_rms = 1.0f;
            if (q_norm_w != nullptr) {
                if (half_d >= 64) ss += __shfl_xor(ss, 32);
                ss += __shfl_xor(ss, 16);
                ss += __shfl_xor(ss, 8);
                ss += __shfl_xor(ss, 4);
                ss += __shfl_xor(ss, 2);
                ss += __shfl_xor(ss, 1);
                inv_rms = rsqrtf(ss * inv_hd + qk_norm_eps);
            }
            uint16_t* q_dst = q_out + ((b * num_heads_q + h) * seq_q + s) * head_dim;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p < num_pairs) {
                    const int d0 = lane + p * 64;
                    float x0 = x0_arr[p];
                    float x1 = x1_arr[p];
                    if (q_norm_w != nullptr) {
                        x0 = x0 * inv_rms * s_qn[d0];
                        x1 = x1 * inv_rms * s_qn[d0 + half_d];
                    }
                    float r0 = x0 * s_cos[d0] - x1 * s_sin[d0];
                    float r1 = x1 * s_cos[d0 + half_d] + x0 * s_sin[d0 + half_d];
                    q_dst[d0] = f32_to_bf16(r0);
                    q_dst[d0 + half_d] = f32_to_bf16(r1);
                }
            }
        } else {
            const int64_t h_kv = h - num_heads_q;
            const int64_t k_off = (num_heads_q + h_kv) * head_dim;
            const int64_t v_off = (num_heads_q + num_heads_kv + h_kv) * head_dim;
            const uint16_t* k_in = row_qkv + k_off;
            const uint16_t* v_in = row_qkv + v_off;
            float k0_arr[2], k1_arr[2], v0_arr[2], v1_arr[2];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p < num_pairs) {
                    const int d0 = lane + p * 64;
                    float k0 = bf16_to_f32(k_in[d0]);
                    float k1 = bf16_to_f32(k_in[d0 + half_d]);
                    float v0 = bf16_to_f32(v_in[d0]);
                    float v1 = bf16_to_f32(v_in[d0 + half_d]);
                    if (qkv_bias != nullptr) {
                        k0 += bf16_to_f32(qkv_bias[k_off + d0]);
                        k1 += bf16_to_f32(qkv_bias[k_off + d0 + half_d]);
                        v0 += bf16_to_f32(qkv_bias[v_off + d0]);
                        v1 += bf16_to_f32(qkv_bias[v_off + d0 + half_d]);
                    }
                    k0_arr[p] = k0;
                    k1_arr[p] = k1;
                    v0_arr[p] = v0;
                    v1_arr[p] = v1;
                    ss += k0 * k0 + k1 * k1;
                }
            }
            float inv_rms = 1.0f;
            if (k_norm_w != nullptr) {
                if (half_d >= 64) ss += __shfl_xor(ss, 32);
                ss += __shfl_xor(ss, 16);
                ss += __shfl_xor(ss, 8);
                ss += __shfl_xor(ss, 4);
                ss += __shfl_xor(ss, 2);
                ss += __shfl_xor(ss, 1);
                inv_rms = rsqrtf(ss * inv_hd + qk_norm_eps);
            }
            const int64_t cache_off = ((b * num_heads_kv + h_kv) * max_len + pos) * head_dim;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p < num_pairs) {
                    const int d0 = lane + p * 64;
                    float k0 = k0_arr[p];
                    float k1 = k1_arr[p];
                    if (k_norm_w != nullptr) {
                        k0 = k0 * inv_rms * s_kn[d0];
                        k1 = k1 * inv_rms * s_kn[d0 + half_d];
                    }
                    float rk0 = k0 * s_cos[d0] - k1 * s_sin[d0];
                    float rk1 = k1 * s_cos[d0 + half_d] + k0 * s_sin[d0 + half_d];
                    if (KV_FP8) {
                        uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache) + cache_off;
                        uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache) + cache_off;
                        kc[d0] = f32_to_fp8_fnuz(rk0, inv_k_scale);
                        kc[d0 + half_d] = f32_to_fp8_fnuz(rk1, inv_k_scale);
                        vc[d0] = f32_to_fp8_fnuz(v0_arr[p], inv_v_scale);
                        vc[d0 + half_d] = f32_to_fp8_fnuz(v1_arr[p], inv_v_scale);
                    } else {
                        uint16_t* kc = reinterpret_cast<uint16_t*>(k_cache) + cache_off;
                        uint16_t* vc = reinterpret_cast<uint16_t*>(v_cache) + cache_off;
                        kc[d0] = f32_to_bf16(rk0);
                        kc[d0 + half_d] = f32_to_bf16(rk1);
                        vc[d0] = f32_to_bf16(v0_arr[p]);
                        vc[d0 + half_d] = f32_to_bf16(v1_arr[p]);
                    }
                }
            }
        }
    }
}

at::Tensor fused_rmsnorm_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    double weight_offset
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "x must be BF16 GPU tensor");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kBFloat16, "weight must be BF16 GPU tensor");
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    at::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    int64_t hidden_dim = x_c.size(-1);
    TORCH_CHECK(hidden_dim % 8 == 0, "hidden_dim must be divisible by 8");
    int64_t rows = x_c.numel() / hidden_dim;
    at::Tensor out = at::empty_like(x_c);
    hipStream_t stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_rmsnorm_kernel<false>),
        dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        nullptr,
        reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        hidden_dim,
        static_cast<float>(eps),
        static_cast<float>(weight_offset)
    );
    return out;
}

at::Tensor fused_add_rmsnorm_cuda(
    const at::Tensor& x,
    at::Tensor residual,
    const at::Tensor& weight,
    double eps,
    double weight_offset
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "x must be BF16 GPU tensor");
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous(),
                "residual must be contiguous BF16 GPU tensor");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kBFloat16, "weight must be BF16 GPU tensor");
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    at::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    int64_t hidden_dim = x_c.size(-1);
    TORCH_CHECK(hidden_dim % 8 == 0 && x_c.numel() == residual.numel(), "Shape mismatch");
    int64_t rows = x_c.numel() / hidden_dim;
    at::Tensor out = at::empty_like(x_c);
    hipStream_t stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_rmsnorm_kernel<true>),
        dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint16_t*>(residual.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        hidden_dim,
        static_cast<float>(eps),
        static_cast<float>(weight_offset)
    );
    return out;
}

template <bool IS_GEGLU>
at::Tensor launch_gated_act_cuda(const at::Tensor& gate_up) {
    TORCH_CHECK(gate_up.is_cuda() && gate_up.scalar_type() == at::kBFloat16, "gate_up must be BF16 GPU tensor");
    at::Tensor gu_c = gate_up.is_contiguous() ? gate_up : gate_up.contiguous();
    int64_t two_inter = gu_c.size(-1);
    TORCH_CHECK(two_inter % 16 == 0, "gate_up last dim must be divisible by 16");
    int64_t inter_dim = two_inter >> 1;
    int64_t rows = gu_c.numel() / two_inter;
    auto out_sizes = gu_c.sizes().vec();
    out_sizes.back() = inter_dim;
    at::Tensor out = at::empty(out_sizes, gu_c.options());
    hipStream_t stream = c10::hip::getCurrentHIPStream(gate_up.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_swiglu_kernel<IS_GEGLU>),
        dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(gu_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        inter_dim
    );
    return out;
}

at::Tensor fused_swiglu_cuda(const at::Tensor& gate_up) {
    return launch_gated_act_cuda<false>(gate_up);
}

at::Tensor fused_geglu_cuda(const at::Tensor& gate_up) {
    return launch_gated_act_cuda<true>(gate_up);
}

at::Tensor fused_rope_kv_write_cuda(
    const at::Tensor& qkv,
    const at::Tensor& cos_tab,
    const at::Tensor& sin_tab,
    at::Tensor k_cache,
    at::Tensor v_cache,
    int64_t pos_offset,
    int64_t num_heads_q,
    int64_t num_heads_kv,
    int64_t head_dim,
    double k_scale,
    double v_scale,
    const c10::optional<at::Tensor>& qkv_bias,
    const c10::optional<at::Tensor>& q_norm_w,
    const c10::optional<at::Tensor>& k_norm_w,
    double qk_norm_eps,
    double qk_norm_weight_offset
) {
    TORCH_CHECK(qkv.dim() == 3 && qkv.scalar_type() == at::kBFloat16, "qkv must be [B, S, D_tot] BF16");
    TORCH_CHECK(cos_tab.scalar_type() == at::kFloat && sin_tab.scalar_type() == at::kFloat, "cos/sin must be FP32");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4, "k_cache/v_cache must be [B, H_kv, max_len, D]");
    TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256, "head_dim must be 64, 128, or 256");

    at::Tensor qkv_c = qkv.is_contiguous() ? qkv : qkv.contiguous();
    const int64_t qkv_tot = (num_heads_q + 2 * num_heads_kv) * head_dim;
    at::Tensor bias_c;
    const uint16_t* bias_ptr = nullptr;
    if (qkv_bias.has_value() && qkv_bias->defined()) {
        TORCH_CHECK(qkv_bias->is_cuda() && qkv_bias->scalar_type() == at::kBFloat16 && qkv_bias->numel() == qkv_tot,
                    "qkv_bias must be BF16 GPU tensor of size (H_q + 2*H_kv)*head_dim");
        bias_c = qkv_bias->is_contiguous() ? *qkv_bias : qkv_bias->contiguous();
        bias_ptr = reinterpret_cast<const uint16_t*>(bias_c.data_ptr());
    }
    at::Tensor qn_c;
    const uint16_t* qn_ptr = nullptr;
    if (q_norm_w.has_value() && q_norm_w->defined()) {
        TORCH_CHECK(q_norm_w->is_cuda() && q_norm_w->scalar_type() == at::kBFloat16 && q_norm_w->numel() == head_dim,
                    "q_norm_w must be BF16 GPU tensor of size head_dim");
        qn_c = q_norm_w->is_contiguous() ? *q_norm_w : q_norm_w->contiguous();
        qn_ptr = reinterpret_cast<const uint16_t*>(qn_c.data_ptr());
    }
    at::Tensor kn_c;
    const uint16_t* kn_ptr = nullptr;
    if (k_norm_w.has_value() && k_norm_w->defined()) {
        TORCH_CHECK(k_norm_w->is_cuda() && k_norm_w->scalar_type() == at::kBFloat16 && k_norm_w->numel() == head_dim,
                    "k_norm_w must be BF16 GPU tensor of size head_dim");
        kn_c = k_norm_w->is_contiguous() ? *k_norm_w : k_norm_w->contiguous();
        kn_ptr = reinterpret_cast<const uint16_t*>(kn_c.data_ptr());
    }

    const int64_t batch = qkv_c.size(0);
    const int64_t seq_q = qkv_c.size(1);
    const int64_t max_len = k_cache.size(2);
    at::Tensor q_out = at::empty({batch, num_heads_q, seq_q, head_dim}, qkv_c.options());

    hipStream_t stream = c10::hip::getCurrentHIPStream(qkv.get_device()).stream();
    dim3 grid(static_cast<uint32_t>(batch * seq_q));
    dim3 block(256);
    const float inv_k = 1.0f / static_cast<float>(k_scale);
    const float inv_v = 1.0f / static_cast<float>(v_scale);
    const float eps_f = static_cast<float>(qk_norm_eps);
    const float off_f = static_cast<float>(qk_norm_weight_offset);

    if (k_cache.scalar_type() == at::kFloat8_e4m3fnuz) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fused_rope_kv_write_kernel<true>),
            grid, block, 0, stream,
            reinterpret_cast<const uint16_t*>(qkv_c.data_ptr()),
            cos_tab.data_ptr<float>(),
            sin_tab.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(q_out.data_ptr()),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            seq_q, max_len, pos_offset, num_heads_q, num_heads_kv, head_dim,
            inv_k, inv_v,
            bias_ptr, qn_ptr, kn_ptr, eps_f, off_f
        );
    } else {
        TORCH_CHECK(k_cache.scalar_type() == at::kBFloat16 && v_cache.scalar_type() == at::kBFloat16,
                    "k_cache/v_cache must be BF16 or float8_e4m3fnuz");
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fused_rope_kv_write_kernel<false>),
            grid, block, 0, stream,
            reinterpret_cast<const uint16_t*>(qkv_c.data_ptr()),
            cos_tab.data_ptr<float>(),
            sin_tab.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(q_out.data_ptr()),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            seq_q, max_len, pos_offset, num_heads_q, num_heads_kv, head_dim,
            inv_k, inv_v,
            bias_ptr, qn_ptr, kn_ptr, eps_f, off_f
        );
    }
    return q_out;
}

__device__ __forceinline__ float2 fp8x2_fnuz_to_f32x2(uint16_t b2) {
    __half2_raw h2 = __hip_cvt_fp8x2_to_halfraw2(b2, __HIP_E4M3_FNUZ);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

template <int M_CONST>
__global__ void fused_fp8_linear_gemv_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ out,
    int64_t M_dyn,
    int64_t N,
    int64_t K
) {
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + wave;
    if (n >= N) return;

    const int M = (M_CONST > 0) ? M_CONST : static_cast<int>(M_dyn);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }

    const uint2* w_vec = reinterpret_cast<const uint2*>(w_fp8 + n * K);
    const int64_t num_vec = K >> 3;  // 8 FP8 bytes per uint2

    for (int64_t idx = lane; idx < num_vec; idx += 64) {
        uint2 wv = w_vec[idx];
        const uint16_t* wp2 = reinterpret_cast<const uint16_t*>(&wv);
        float2 wf0 = fp8x2_fnuz_to_f32x2(wp2[0]);
        float2 wf1 = fp8x2_fnuz_to_f32x2(wp2[1]);
        float2 wf2 = fp8x2_fnuz_to_f32x2(wp2[2]);
        float2 wf3 = fp8x2_fnuz_to_f32x2(wp2[3]);

        const int64_t k_base = idx << 3;
        if (M_CONST == 1) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + k_base);
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
            acc[0] += wf0.x * bf16_to_f32(xp[0]) + wf0.y * bf16_to_f32(xp[1]);
            acc[0] += wf1.x * bf16_to_f32(xp[2]) + wf1.y * bf16_to_f32(xp[3]);
            acc[0] += wf2.x * bf16_to_f32(xp[4]) + wf2.y * bf16_to_f32(xp[5]);
            acc[0] += wf3.x * bf16_to_f32(xp[6]) + wf3.y * bf16_to_f32(xp[7]);
        } else {
            for (int m = 0; m < M; ++m) {
                uint4 xv = *reinterpret_cast<const uint4*>(x + m * K + k_base);
                const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
                acc[m] += wf0.x * bf16_to_f32(xp[0]) + wf0.y * bf16_to_f32(xp[1]);
                acc[m] += wf1.x * bf16_to_f32(xp[2]) + wf1.y * bf16_to_f32(xp[3]);
                acc[m] += wf2.x * bf16_to_f32(xp[4]) + wf2.y * bf16_to_f32(xp[5]);
                acc[m] += wf3.x * bf16_to_f32(xp[6]) + wf3.y * bf16_to_f32(xp[7]);
            }
        }
    }

    const float scale = w_scale[n];
    for (int m = 0; m < M; ++m) {
        float sum = acc[m];
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            sum += __shfl_xor(sum, offset, 64);
        }
        if (lane == 0) {
            out[m * N + n] = f32_to_bf16(sum * scale);
        }
    }
}

__global__ void fused_dynamic_fp8_quant_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    int64_t K
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + row * K);
    const int64_t num_vec = K >> 3;  // 8 BF16 per uint4

    float max_abs = 0.0f;
    for (int64_t idx = tid; idx < num_vec; idx += 256) {
        uint4 xv = x_vec[idx];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = fabsf(bf16_to_f32(xp[k]));
            if (v > max_abs) max_abs = v;
        }
    }

    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        float other = __shfl_xor(max_abs, offset, 64);
        if (other > max_abs) max_abs = other;
    }
    __shared__ float s_max[4];
    if (lane == 0) s_max[wave] = max_abs;
    __syncthreads();

    float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float scale = fmaxf(row_max / 240.0f, 1e-6f);
    float inv_scale = 1.0f / scale;
    if (tid == 0) {
        x_scale[row] = scale;
    }

    uint2* out_vec = reinterpret_cast<uint2*>(x_fp8 + row * K);
    for (int64_t idx = tid; idx < num_vec; idx += 256) {
        uint4 xv = x_vec[idx];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
        uint2 ov;
        uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            op[k] = f32_to_fp8_fnuz(bf16_to_f32(xp[k]), inv_scale);
        }
        out_vec[idx] = ov;
    }
}

at::Tensor fused_fp8_linear_gemv_cuda(
    const at::Tensor& x,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "x must be BF16 GPU tensor");
    TORCH_CHECK(w_fp8.is_cuda() && w_fp8.scalar_type() == at::kFloat8_e4m3fnuz && w_fp8.is_contiguous(),
                "w_fp8 must be contiguous float8_e4m3fnuz GPU tensor");
    TORCH_CHECK(w_scale.is_cuda() && w_scale.scalar_type() == at::kFloat && w_scale.is_contiguous(),
                "w_scale must be contiguous FP32 GPU tensor");

    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    const int64_t N = w_fp8.size(0);
    const int64_t K = w_fp8.size(1);
    const int64_t M = x_c.numel() / K;
    TORCH_CHECK(x_c.size(-1) == K && K % 16 == 0, "K mismatch or not divisible by 16");
    TORCH_CHECK(M >= 1 && M <= 8, "fp8_linear_gemv supports 1 <= M <= 8, got M=", M);

    auto out_sizes = x_c.sizes().vec();
    out_sizes.back() = N;
    at::Tensor out = at::empty(out_sizes, x_c.options());

    hipStream_t stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    dim3 grid(static_cast<uint32_t>((N + 3) / 4));
    dim3 block(256);

    if (M == 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fused_fp8_linear_gemv_kernel<1>),
            grid, block, 0, stream,
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
            w_scale.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            1, N, K
        );
    } else if (M == 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fused_fp8_linear_gemv_kernel<8>),
            grid, block, 0, stream,
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
            w_scale.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            8, N, K
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fused_fp8_linear_gemv_kernel<0>),
            grid, block, 0, stream,
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
            w_scale.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            M, N, K
        );
    }
    return out;
}

std::tuple<at::Tensor, at::Tensor> fused_dynamic_fp8_quant_cuda(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "x must be BF16 GPU tensor");
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    const int64_t K = x_c.size(-1);
    TORCH_CHECK(K % 8 == 0, "K must be divisible by 8");
    const int64_t M = x_c.numel() / K;

    at::Tensor x_fp8 = at::empty({M, K}, x_c.options().dtype(at::kFloat8_e4m3fnuz));
    at::Tensor x_scale = at::empty({M, 1}, x_c.options().dtype(at::kFloat));
    hipStream_t stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    hipLaunchKernelGGL(
        fused_dynamic_fp8_quant_kernel,
        dim3(static_cast<uint32_t>(M)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint8_t*>(x_fp8.data_ptr()),
        x_scale.data_ptr<float>(),
        K
    );
    return std::make_tuple(x_fp8, x_scale);
}

template <bool HAS_RESIDUAL>
__global__ void fused_rmsnorm_fp8_quant_kernel(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ weight,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t hidden_dim,
    float eps,
    float weight_offset
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + row * hidden_dim);
    uint4* res_vec = HAS_RESIDUAL ? reinterpret_cast<uint4*>(residual + row * hidden_dim) : nullptr;
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
    uint2* out_vec = reinterpret_cast<uint2*>(out_fp8 + row * hidden_dim);
    const int64_t num_vec = hidden_dim >> 3;

    float sum_sq = 0.0f;
    float reg_vals[16];
    const bool use_reg_cache = (num_vec <= 512);

    for (int iter = 0, idx = tid; idx < num_vec; ++iter, idx += 256) {
        uint4 xv = x_vec[idx];
        uint16_t* xp = reinterpret_cast<uint16_t*>(&xv);
        if (HAS_RESIDUAL) {
            uint4 rv = res_vec[idx];
            uint16_t* rp = reinterpret_cast<uint16_t*>(&rv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = bf16_to_f32(xp[k]) + bf16_to_f32(rp[k]);
                rp[k] = f32_to_bf16(v);
                sum_sq += v * v;
                if (use_reg_cache) reg_vals[iter * 8 + k] = v;
            }
            res_vec[idx] = rv;
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = bf16_to_f32(xp[k]);
                sum_sq += v * v;
                if (use_reg_cache) reg_vals[iter * 8 + k] = v;
            }
        }
    }

    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor(sum_sq, offset, 64);
    }
    __shared__ float s_wave[4];
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    float total_sq = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    float rstd = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

    float max_abs = 0.0f;
    if (use_reg_cache) {
        for (int iter = 0, idx = tid; idx < num_vec; ++iter, idx += 256) {
            uint4 wv = w_vec[idx];
            uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = reg_vals[iter * 8 + k] * rstd * (bf16_to_f32(wp[k]) + weight_offset);
                reg_vals[iter * 8 + k] = y;
                float av = fabsf(y);
                if (av > max_abs) max_abs = av;
            }
        }
    } else {
        const uint4* src_vec = HAS_RESIDUAL ? res_vec : x_vec;
        for (int64_t idx = tid; idx < num_vec; idx += 256) {
            uint4 sv = src_vec[idx];
            uint4 wv = w_vec[idx];
            uint16_t* sp = reinterpret_cast<uint16_t*>(&sv);
            uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = bf16_to_f32(sp[k]) * rstd * (bf16_to_f32(wp[k]) + weight_offset);
                float av = fabsf(y);
                if (av > max_abs) max_abs = av;
            }
        }
    }

    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        float other = __shfl_xor(max_abs, offset, 64);
        if (other > max_abs) max_abs = other;
    }
    __shared__ float s_max[4];
    if (lane == 0) s_max[wave] = max_abs;
    __syncthreads();

    float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float scale = fmaxf(row_max / 240.0f, 1e-6f);
    float inv_scale = 1.0f / scale;
    if (tid == 0) out_scale[row] = scale;

    if (use_reg_cache) {
        for (int iter = 0, idx = tid; idx < num_vec; ++iter, idx += 256) {
            uint2 ov;
            uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                op[k] = f32_to_fp8_fnuz(reg_vals[iter * 8 + k], inv_scale);
            }
            out_vec[idx] = ov;
        }
    } else {
        const uint4* src_vec = HAS_RESIDUAL ? res_vec : x_vec;
        for (int64_t idx = tid; idx < num_vec; idx += 256) {
            uint4 sv = src_vec[idx];
            uint4 wv = w_vec[idx];
            uint16_t* sp = reinterpret_cast<uint16_t*>(&sv);
            uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
            uint2 ov;
            uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = bf16_to_f32(sp[k]) * rstd * (bf16_to_f32(wp[k]) + weight_offset);
                op[k] = f32_to_fp8_fnuz(y, inv_scale);
            }
            out_vec[idx] = ov;
        }
    }
}

template <bool IS_GEGLU>
__global__ void fused_swiglu_fp8_quant_kernel(
    const uint16_t* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t inter_dim
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int64_t num_vec = inter_dim >> 3;

    const uint4* g_vec = reinterpret_cast<const uint4*>(gate_up + row * (2 * inter_dim));
    const uint4* u_vec = reinterpret_cast<const uint4*>(gate_up + row * (2 * inter_dim) + inter_dim);
    uint2* o_vec = reinterpret_cast<uint2*>(out_fp8 + row * inter_dim);

    __shared__ float s_max[8];
    float max_abs = 0.0f;

    if (num_vec <= 2048) {
        float vals[4][8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t idx = tid + c * 512;
            if (idx < num_vec) {
                uint4 gv = g_vec[idx];
                uint4 uv = u_vec[idx];
                uint16_t* gp = reinterpret_cast<uint16_t*>(&gv);
                uint16_t* up = reinterpret_cast<uint16_t*>(&uv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float g = bf16_to_f32(gp[k]);
                    float u = bf16_to_f32(up[k]);
                    float act = IS_GEGLU
                        ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                        : (g / (1.0f + __expf(-g)));
                    float v = act * u;
                    vals[c][k] = v;
                    float av = fabsf(v);
                    if (av > max_abs) max_abs = av;
                }
            }
        }
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            float other = __shfl_xor(max_abs, offset, 64);
            if (other > max_abs) max_abs = other;
        }
        if (lane == 0) s_max[wave] = max_abs;
        __syncthreads();

        float row_max = fmaxf(
            fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
            fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7]))
        );
        float scale = fmaxf(row_max / 240.0f, 1e-6f);
        float inv_scale = 1.0f / scale;
        if (tid == 0) out_scale[row] = scale;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t idx = tid + c * 512;
            if (idx < num_vec) {
                uint2 ov;
                uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    op[k] = f32_to_fp8_fnuz(vals[c][k], inv_scale);
                }
                o_vec[idx] = ov;
            }
        }
        return;
    }

    for (int64_t idx = tid; idx < num_vec; idx += 512) {
        uint4 gv = g_vec[idx];
        uint4 uv = u_vec[idx];
        uint16_t* gp = reinterpret_cast<uint16_t*>(&gv);
        uint16_t* up = reinterpret_cast<uint16_t*>(&uv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g = bf16_to_f32(gp[k]);
            float u = bf16_to_f32(up[k]);
            float act = IS_GEGLU
                ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                : (g / (1.0f + __expf(-g)));
            float av = fabsf(act * u);
            if (av > max_abs) max_abs = av;
        }
    }

    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        float other = __shfl_xor(max_abs, offset, 64);
        if (other > max_abs) max_abs = other;
    }
    if (lane == 0) s_max[wave] = max_abs;
    __syncthreads();

    float row_max = fmaxf(
        fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
        fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7]))
    );
    float scale = fmaxf(row_max / 240.0f, 1e-6f);
    float inv_scale = 1.0f / scale;
    if (tid == 0) out_scale[row] = scale;

    for (int64_t idx = tid; idx < num_vec; idx += 512) {
        uint4 gv = g_vec[idx];
        uint4 uv = u_vec[idx];
        uint16_t* gp = reinterpret_cast<uint16_t*>(&gv);
        uint16_t* up = reinterpret_cast<uint16_t*>(&uv);
        uint2 ov;
        uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g = bf16_to_f32(gp[k]);
            float u = bf16_to_f32(up[k]);
            float act = IS_GEGLU
                ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                : (g / (1.0f + __expf(-g)));
            op[k] = f32_to_fp8_fnuz(act * u, inv_scale);
        }
        o_vec[idx] = ov;
    }
}

using fp32x4_t = float __attribute__((ext_vector_type(4)));

__global__ void fused_fp8_gemm_skinny_kernel(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int col = lane & 15;
    const int grp = lane >> 4;
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * 16;

    fp32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* w_row = w_fp8 + (n_base + col) * K;
    const uint8_t* x_row = (col < M) ? (x_fp8 + col * K) : nullptr;

    for (int64_t k = static_cast<int64_t>(wave) * 64; k < K; k += 256) {
        uint4 wv = *reinterpret_cast<const uint4*>(w_row + k + grp * 16);
        uint4 xv = (col < M) ? *reinterpret_cast<const uint4*>(x_row + k + grp * 16) : make_uint4(0, 0, 0, 0);
        const int64_t* wp64 = reinterpret_cast<const int64_t*>(&wv);
        const int64_t* xp64 = reinterpret_cast<const int64_t*>(&xv);
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[0], wp64[0], acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[1], wp64[1], acc, 0, 0, 0);
    }

    __shared__ float s_acc[4][16][16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_acc[wave][grp * 4 + i][col] = acc[i];
    }
    __syncthreads();

    if (wave == 0) {
        const float ws = w_scale[n_base + col];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = grp * 4 + i;
            if (m < M) {
                float sum = s_acc[0][m][col] + s_acc[1][m][col] + s_acc[2][m][col] + s_acc[3][m][col];
                out[m * N + n_base + col] = f32_to_bf16(sum * x_scale[m] * ws);
            }
        }
    }
}

std::tuple<at::Tensor, at::Tensor> fused_rmsnorm_fp8_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    double weight_offset
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "x must be BF16 GPU tensor");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kBFloat16, "weight must be BF16 GPU tensor");
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    at::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t hidden_dim = x_c.size(-1);
    TORCH_CHECK(hidden_dim % 8 == 0, "hidden_dim must be divisible by 8");
    const int64_t rows = x_c.numel() / hidden_dim;
    at::Tensor out_fp8 = at::empty({rows, hidden_dim}, x_c.options().dtype(at::kFloat8_e4m3fnuz));
    at::Tensor out_scale = at::empty({rows, 1}, x_c.options().dtype(at::kFloat));
    hipStream_t stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_rmsnorm_fp8_quant_kernel<false>),
        dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        nullptr,
        reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_scale.data_ptr<float>(),
        hidden_dim,
        static_cast<float>(eps),
        static_cast<float>(weight_offset)
    );
    return std::make_tuple(out_fp8, out_scale);
}

std::tuple<at::Tensor, at::Tensor> fused_add_rmsnorm_fp8_quant_cuda(
    const at::Tensor& x,
    at::Tensor residual,
    const at::Tensor& weight,
    double eps,
    double weight_offset
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "x must be BF16 GPU tensor");
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous(),
                "residual must be contiguous BF16 GPU tensor");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kBFloat16, "weight must be BF16 GPU tensor");
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    at::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t hidden_dim = x_c.size(-1);
    TORCH_CHECK(hidden_dim % 8 == 0 && x_c.numel() == residual.numel(), "Shape mismatch");
    const int64_t rows = x_c.numel() / hidden_dim;
    at::Tensor out_fp8 = at::empty({rows, hidden_dim}, x_c.options().dtype(at::kFloat8_e4m3fnuz));
    at::Tensor out_scale = at::empty({rows, 1}, x_c.options().dtype(at::kFloat));
    hipStream_t stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_rmsnorm_fp8_quant_kernel<true>),
        dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint16_t*>(residual.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_scale.data_ptr<float>(),
        hidden_dim,
        static_cast<float>(eps),
        static_cast<float>(weight_offset)
    );
    return std::make_tuple(out_fp8, out_scale);
}

template <bool IS_GEGLU>
std::tuple<at::Tensor, at::Tensor> launch_gated_act_fp8_quant_cuda(const at::Tensor& gate_up) {
    TORCH_CHECK(gate_up.is_cuda() && gate_up.scalar_type() == at::kBFloat16, "gate_up must be BF16 GPU tensor");
    at::Tensor gu_c = gate_up.is_contiguous() ? gate_up : gate_up.contiguous();
    const int64_t two_inter = gu_c.size(-1);
    TORCH_CHECK(two_inter % 16 == 0, "gate_up last dim must be divisible by 16");
    const int64_t inter_dim = two_inter >> 1;
    const int64_t rows = gu_c.numel() / two_inter;
    at::Tensor out_fp8 = at::empty({rows, inter_dim}, gu_c.options().dtype(at::kFloat8_e4m3fnuz));
    at::Tensor out_scale = at::empty({rows, 1}, gu_c.options().dtype(at::kFloat));
    hipStream_t stream = c10::hip::getCurrentHIPStream(gate_up.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_swiglu_fp8_quant_kernel<IS_GEGLU>),
        dim3(static_cast<uint32_t>(rows)), dim3(512), 0, stream,
        reinterpret_cast<const uint16_t*>(gu_c.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_scale.data_ptr<float>(),
        inter_dim
    );
    return std::make_tuple(out_fp8, out_scale);
}

std::tuple<at::Tensor, at::Tensor> fused_swiglu_fp8_quant_cuda(const at::Tensor& gate_up) {
    return launch_gated_act_fp8_quant_cuda<false>(gate_up);
}

std::tuple<at::Tensor, at::Tensor> fused_geglu_fp8_quant_cuda(const at::Tensor& gate_up) {
    return launch_gated_act_fp8_quant_cuda<true>(gate_up);
}

__global__ void fused_bhsd_transpose_fp8_quant_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim
) {
    const int64_t bs = blockIdx.x;
    const int64_t b = bs / seq_len;
    const int64_t s = bs % seq_len;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int64_t hidden = num_heads * head_dim;
    const int64_t num_vec = hidden >> 3;

    uint2* o_vec = reinterpret_cast<uint2*>(out_fp8 + bs * hidden);
    float vals[8][8];
    float max_abs = 0.0f;

    for (int64_t idx = tid, c = 0; idx < num_vec; idx += 256, ++c) {
        const int64_t elem = idx << 3;
        const int64_t h = elem / head_dim;
        const int64_t d = elem % head_dim;
        const uint4 v = *reinterpret_cast<const uint4*>(
            x + ((b * num_heads + h) * seq_len + s) * head_dim + d
        );
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = bf16_to_f32(vp[k]);
            vals[c][k] = fv;
            float av = fabsf(fv);
            if (av > max_abs) max_abs = av;
        }
    }

    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        float other = __shfl_xor(max_abs, offset, 64);
        if (other > max_abs) max_abs = other;
    }
    __shared__ float s_max[4];
    if (lane == 0) s_max[wave] = max_abs;
    __syncthreads();

    float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float scale = fmaxf(row_max / 240.0f, 1e-6f);
    float inv_scale = 1.0f / scale;
    if (tid == 0) out_scale[bs] = scale;

    for (int64_t idx = tid, c = 0; idx < num_vec; idx += 256, ++c) {
        uint2 ov;
        uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            op[k] = f32_to_fp8_fnuz(vals[c][k], inv_scale);
        }
        o_vec[idx] = ov;
    }
}

std::tuple<at::Tensor, at::Tensor> fused_bhsd_transpose_fp8_quant_cuda(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 4,
                "x must be [B, H, S, D] BF16 GPU tensor");
    at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    const int64_t batch = x_c.size(0);
    const int64_t num_heads = x_c.size(1);
    const int64_t seq_len = x_c.size(2);
    const int64_t head_dim = x_c.size(3);
    TORCH_CHECK(head_dim % 8 == 0, "head_dim must be divisible by 8");
    const int64_t hidden = num_heads * head_dim;
    TORCH_CHECK(hidden <= 16384, "hidden_dim must be <= 16384");
    const int64_t rows = batch * seq_len;
    at::Tensor out_fp8 = at::empty({rows, hidden}, x_c.options().dtype(at::kFloat8_e4m3fnuz));
    at::Tensor out_scale = at::empty({rows, 1}, x_c.options().dtype(at::kFloat));
    hipStream_t stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    hipLaunchKernelGGL(
        fused_bhsd_transpose_fp8_quant_kernel,
        dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_scale.data_ptr<float>(),
        seq_len,
        num_heads,
        head_dim
    );
    return std::make_tuple(out_fp8, out_scale);
}

at::Tensor fused_fp8_gemm_skinny_cuda(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale
) {
    TORCH_CHECK(x_fp8.is_cuda() && x_fp8.scalar_type() == at::kFloat8_e4m3fnuz && x_fp8.is_contiguous(),
                "x_fp8 must be contiguous float8_e4m3fnuz GPU tensor");
    TORCH_CHECK(w_fp8.is_cuda() && w_fp8.scalar_type() == at::kFloat8_e4m3fnuz && w_fp8.is_contiguous(),
                "w_fp8 must be contiguous float8_e4m3fnuz GPU tensor");
    TORCH_CHECK(x_scale.is_cuda() && x_scale.scalar_type() == at::kFloat && x_scale.is_contiguous(),
                "x_scale must be contiguous FP32 GPU tensor");
    TORCH_CHECK(w_scale.is_cuda() && w_scale.scalar_type() == at::kFloat && w_scale.is_contiguous(),
                "w_scale must be contiguous FP32 GPU tensor");

    const int64_t M = x_fp8.size(0);
    const int64_t K = x_fp8.size(1);
    const int64_t N = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == K && K % 256 == 0 && N % 16 == 0, "Shape mismatch for fp8_gemm_skinny");
    TORCH_CHECK(M >= 1 && M <= 16, "fp8_gemm_skinny supports 1 <= M <= 16, got M=", M);

    at::Tensor out = at::empty({M, N}, x_fp8.options().dtype(at::kBFloat16));
    hipStream_t stream = c10::hip::getCurrentHIPStream(x_fp8.get_device()).stream();
    hipLaunchKernelGGL(
        fused_fp8_gemm_skinny_kernel,
        dim3(static_cast<uint32_t>(N / 16)), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
        x_scale.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        M, N, K
    );
    return out;
}

__global__ void fused_fp8_gemm_skinny_splitk_kernel(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    float* __restrict__ partials,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t split_k
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int col = lane & 15;
    const int grp = lane >> 4;
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * 16;
    const int64_t sk = static_cast<int64_t>(blockIdx.y);

    const int64_t k_blocks = K / 256;
    const int64_t blocks_per_sk = (k_blocks + split_k - 1) / split_k;
    const int64_t k_start = sk * blocks_per_sk * 256;
    int64_t k_end = (sk + 1) * blocks_per_sk * 256;
    if (k_end > K) k_end = K;

    fp32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* w_row = w_fp8 + (n_base + col) * K;
    const uint8_t* x_row = (col < M) ? (x_fp8 + col * K) : nullptr;

    for (int64_t k = k_start + static_cast<int64_t>(wave) * 64; k < k_end; k += 256) {
        uint4 wv = *reinterpret_cast<const uint4*>(w_row + k + grp * 16);
        uint4 xv = (col < M) ? *reinterpret_cast<const uint4*>(x_row + k + grp * 16) : make_uint4(0, 0, 0, 0);
        const int64_t* wp64 = reinterpret_cast<const int64_t*>(&wv);
        const int64_t* xp64 = reinterpret_cast<const int64_t*>(&xv);
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[0], wp64[0], acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[1], wp64[1], acc, 0, 0, 0);
    }

    __shared__ float s_acc[4][16][16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_acc[wave][grp * 4 + i][col] = acc[i];
    }
    __syncthreads();

    if (wave == 0) {
        const float ws = w_scale[n_base + col];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = grp * 4 + i;
            if (m < M) {
                float sum = s_acc[0][m][col] + s_acc[1][m][col] + s_acc[2][m][col] + s_acc[3][m][col];
                partials[(sk * M + m) * N + n_base + col] = sum * x_scale[m] * ws;
            }
        }
    }
}

template <bool OUT_FP8>
__global__ void fused_splitk_reduce_add_rmsnorm_kernel(
    const float* __restrict__ partials,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ weight,
    void* __restrict__ out_ptr,
    float* __restrict__ out_scale,
    int64_t M,
    int64_t N,
    int64_t split_k,
    float eps
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    uint4* res_vec = reinterpret_cast<uint4*>(residual + row * N);
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
    const int64_t num_vec = N >> 3;  // 8 elements per uint4

    float sum_sq = 0.0f;
    float reg_vals[16];
    const bool use_reg_cache = (num_vec <= 512);

    for (int iter = 0, idx = tid; idx < num_vec; ++iter, idx += 256) {
        uint4 rv = res_vec[idx];
        uint16_t* rp = reinterpret_cast<uint16_t*>(&rv);
        const int64_t col_base = static_cast<int64_t>(idx) << 3;
        float acc_v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc_v[k] = bf16_to_f32(rp[k]);
        }
        for (int64_t sk = 0; sk < split_k; ++sk) {
            const float* p_ptr = partials + (sk * M + row) * N + col_base;
            float4 p0 = *reinterpret_cast<const float4*>(p_ptr);
            float4 p1 = *reinterpret_cast<const float4*>(p_ptr + 4);
            acc_v[0] += p0.x; acc_v[1] += p0.y; acc_v[2] += p0.z; acc_v[3] += p0.w;
            acc_v[4] += p1.x; acc_v[5] += p1.y; acc_v[6] += p1.z; acc_v[7] += p1.w;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            rp[k] = f32_to_bf16(acc_v[k]);
            sum_sq += acc_v[k] * acc_v[k];
            if (use_reg_cache) reg_vals[iter * 8 + k] = acc_v[k];
        }
        res_vec[idx] = rv;
    }

    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor(sum_sq, offset, 64);
    }
    __shared__ float s_wave[4];
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    float total_sq = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    float rstd = rsqrtf(total_sq / static_cast<float>(N) + eps);

    if (OUT_FP8) {
        float max_abs = 0.0f;
        if (use_reg_cache) {
            for (int iter = 0, idx = tid; idx < num_vec; ++iter, idx += 256) {
                uint4 wv = w_vec[idx];
                uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float y = reg_vals[iter * 8 + k] * rstd * bf16_to_f32(wp[k]);
                    reg_vals[iter * 8 + k] = y;
                    float av = fabsf(y);
                    if (av > max_abs) max_abs = av;
                }
            }
        } else {
            for (int64_t idx = tid; idx < num_vec; idx += 256) {
                uint4 rv = res_vec[idx];
                uint4 wv = w_vec[idx];
                uint16_t* rp = reinterpret_cast<uint16_t*>(&rv);
                uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float y = bf16_to_f32(rp[k]) * rstd * bf16_to_f32(wp[k]);
                    float av = fabsf(y);
                    if (av > max_abs) max_abs = av;
                }
            }
        }

        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            float other = __shfl_xor(max_abs, offset, 64);
            if (other > max_abs) max_abs = other;
        }
        __shared__ float s_max[4];
        if (lane == 0) s_max[wave] = max_abs;
        __syncthreads();

        float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float scale = fmaxf(row_max / 240.0f, 1e-6f);
        float inv_scale = 1.0f / scale;
        if (tid == 0) out_scale[row] = scale;

        uint2* out_vec = reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out_ptr) + row * N);
        if (use_reg_cache) {
            for (int iter = 0, idx = tid; idx < num_vec; ++iter, idx += 256) {
                uint2 ov;
                uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    op[k] = f32_to_fp8_fnuz(reg_vals[iter * 8 + k], inv_scale);
                }
                out_vec[idx] = ov;
            }
        } else {
            for (int64_t idx = tid; idx < num_vec; idx += 256) {
                uint4 rv = res_vec[idx];
                uint4 wv = w_vec[idx];
                uint16_t* rp = reinterpret_cast<uint16_t*>(&rv);
                uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
                uint2 ov;
                uint8_t* op = reinterpret_cast<uint8_t*>(&ov);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float y = bf16_to_f32(rp[k]) * rstd * bf16_to_f32(wp[k]);
                    op[k] = f32_to_fp8_fnuz(y, inv_scale);
                }
                out_vec[idx] = ov;
            }
        }
    } else {
        uint4* out_vec = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_ptr) + row * N);
        if (use_reg_cache) {
            for (int iter = 0, idx = tid; idx < num_vec; ++iter, idx += 256) {
                uint4 wv = w_vec[idx];
                uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
                uint4 ov;
                uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    op[k] = f32_to_bf16(reg_vals[iter * 8 + k] * rstd * bf16_to_f32(wp[k]));
                }
                out_vec[idx] = ov;
            }
        } else {
            for (int64_t idx = tid; idx < num_vec; idx += 256) {
                uint4 rv = res_vec[idx];
                uint4 wv = w_vec[idx];
                uint16_t* rp = reinterpret_cast<uint16_t*>(&rv);
                uint16_t* wp = reinterpret_cast<uint16_t*>(&wv);
                uint4 ov;
                uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    op[k] = f32_to_bf16(bf16_to_f32(rp[k]) * rstd * bf16_to_f32(wp[k]));
                }
                out_vec[idx] = ov;
            }
        }
    }
}

__global__ void fused_fp8_gemm_skinny_2n_kernel(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int col = lane & 15;
    const int grp = lane >> 4;
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * 32;

    fp32x4_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    fp32x4_t acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* w_row0 = w_fp8 + (n_base + col) * K;
    const uint8_t* w_row1 = w_fp8 + (n_base + 16 + col) * K;
    const uint8_t* x_row = (col < M) ? (x_fp8 + col * K) : nullptr;

    for (int64_t k = static_cast<int64_t>(wave) * 64; k < K; k += 256) {
        uint4 wv0 = *reinterpret_cast<const uint4*>(w_row0 + k + grp * 16);
        uint4 wv1 = *reinterpret_cast<const uint4*>(w_row1 + k + grp * 16);
        uint4 xv = (col < M) ? *reinterpret_cast<const uint4*>(x_row + k + grp * 16) : make_uint4(0, 0, 0, 0);
        const int64_t* wp0 = reinterpret_cast<const int64_t*>(&wv0);
        const int64_t* wp1 = reinterpret_cast<const int64_t*>(&wv1);
        const int64_t* xp64 = reinterpret_cast<const int64_t*>(&xv);
        acc0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[0], wp0[0], acc0, 0, 0, 0);
        acc1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[0], wp1[0], acc1, 0, 0, 0);
        acc0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[1], wp0[1], acc0, 0, 0, 0);
        acc1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(xp64[1], wp1[1], acc1, 0, 0, 0);
    }

    __shared__ float s_acc[4][16][32];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_acc[wave][grp * 4 + i][col] = acc0[i];
        s_acc[wave][grp * 4 + i][16 + col] = acc1[i];
    }
    __syncthreads();

    if (wave == 0) {
        const float ws0 = w_scale[n_base + col];
        const float ws1 = w_scale[n_base + 16 + col];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = grp * 4 + i;
            if (m < M) {
                const float xs = x_scale[m];
                float sum0 = s_acc[0][m][col] + s_acc[1][m][col] + s_acc[2][m][col] + s_acc[3][m][col];
                float sum1 = s_acc[0][m][16 + col] + s_acc[1][m][16 + col] + s_acc[2][m][16 + col] + s_acc[3][m][16 + col];
                out[m * N + n_base + col] = f32_to_bf16(sum0 * xs * ws0);
                out[m * N + n_base + 16 + col] = f32_to_bf16(sum1 * xs * ws1);
            }
        }
    }
}

at::Tensor fused_fp8_gemm_skinny_splitk_cuda(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale,
    int64_t split_k
) {
    TORCH_CHECK(x_fp8.is_cuda() && x_fp8.scalar_type() == at::kFloat8_e4m3fnuz && x_fp8.is_contiguous(),
                "x_fp8 must be contiguous float8_e4m3fnuz GPU tensor");
    TORCH_CHECK(w_fp8.is_cuda() && w_fp8.scalar_type() == at::kFloat8_e4m3fnuz && w_fp8.is_contiguous(),
                "w_fp8 must be contiguous float8_e4m3fnuz GPU tensor");
    TORCH_CHECK(x_scale.is_cuda() && x_scale.scalar_type() == at::kFloat && x_scale.is_contiguous(),
                "x_scale must be contiguous FP32 GPU tensor");
    TORCH_CHECK(w_scale.is_cuda() && w_scale.scalar_type() == at::kFloat && w_scale.is_contiguous(),
                "w_scale must be contiguous FP32 GPU tensor");
    const int64_t M = x_fp8.size(0);
    const int64_t K = x_fp8.size(1);
    const int64_t N = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == K && K % 256 == 0 && N % 16 == 0, "Shape mismatch for fp8_gemm_skinny_splitk");
    TORCH_CHECK(M >= 1 && M <= 16 && split_k >= 1, "Invalid M or split_k");

    at::Tensor partials = at::empty({split_k, M, N}, x_fp8.options().dtype(at::kFloat));
    hipStream_t stream = c10::hip::getCurrentHIPStream(x_fp8.get_device()).stream();
    hipLaunchKernelGGL(
        fused_fp8_gemm_skinny_splitk_kernel,
        dim3(static_cast<uint32_t>(N / 16), static_cast<uint32_t>(split_k)), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
        x_scale.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        partials.data_ptr<float>(),
        M, N, K, split_k
    );
    return partials;
}

std::tuple<at::Tensor, at::Tensor> fused_splitk_reduce_add_rmsnorm_fp8_quant_cuda(
    const at::Tensor& partials,
    at::Tensor residual,
    const at::Tensor& weight,
    double eps
) {
    TORCH_CHECK(partials.is_cuda() && partials.scalar_type() == at::kFloat && partials.is_contiguous(),
                "partials must be contiguous FP32 GPU tensor");
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous(),
                "residual must be contiguous BF16 GPU tensor");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kBFloat16, "weight must be BF16 GPU tensor");
    at::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t split_k = partials.size(0);
    const int64_t M = partials.size(1);
    const int64_t N = partials.size(2);
    TORCH_CHECK(N % 8 == 0 && residual.numel() == M * N, "Shape mismatch");

    at::Tensor out_fp8 = at::empty({M, N}, residual.options().dtype(at::kFloat8_e4m3fnuz));
    at::Tensor out_scale = at::empty({M, 1}, residual.options().dtype(at::kFloat));
    hipStream_t stream = c10::hip::getCurrentHIPStream(partials.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_splitk_reduce_add_rmsnorm_kernel<true>),
        dim3(static_cast<uint32_t>(M)), dim3(256), 0, stream,
        partials.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(residual.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
        out_fp8.data_ptr(),
        out_scale.data_ptr<float>(),
        M, N, split_k, static_cast<float>(eps)
    );
    return std::make_tuple(out_fp8, out_scale);
}

at::Tensor fused_splitk_reduce_add_rmsnorm_cuda(
    const at::Tensor& partials,
    at::Tensor residual,
    const at::Tensor& weight,
    double eps
) {
    TORCH_CHECK(partials.is_cuda() && partials.scalar_type() == at::kFloat && partials.is_contiguous(),
                "partials must be contiguous FP32 GPU tensor");
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous(),
                "residual must be contiguous BF16 GPU tensor");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kBFloat16, "weight must be BF16 GPU tensor");
    at::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t split_k = partials.size(0);
    const int64_t M = partials.size(1);
    const int64_t N = partials.size(2);
    TORCH_CHECK(N % 8 == 0 && residual.numel() == M * N, "Shape mismatch");

    at::Tensor out = at::empty_like(residual);
    hipStream_t stream = c10::hip::getCurrentHIPStream(partials.get_device()).stream();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fused_splitk_reduce_add_rmsnorm_kernel<false>),
        dim3(static_cast<uint32_t>(M)), dim3(256), 0, stream,
        partials.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(residual.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
        out.data_ptr(),
        nullptr,
        M, N, split_k, static_cast<float>(eps)
    );
    return out;
}

at::Tensor fused_fp8_gemm_skinny_2n_cuda(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale
) {
    TORCH_CHECK(x_fp8.is_cuda() && x_fp8.scalar_type() == at::kFloat8_e4m3fnuz && x_fp8.is_contiguous(),
                "x_fp8 must be contiguous float8_e4m3fnuz GPU tensor");
    TORCH_CHECK(w_fp8.is_cuda() && w_fp8.scalar_type() == at::kFloat8_e4m3fnuz && w_fp8.is_contiguous(),
                "w_fp8 must be contiguous float8_e4m3fnuz GPU tensor");
    TORCH_CHECK(x_scale.is_cuda() && x_scale.scalar_type() == at::kFloat && x_scale.is_contiguous(),
                "x_scale must be contiguous FP32 GPU tensor");
    TORCH_CHECK(w_scale.is_cuda() && w_scale.scalar_type() == at::kFloat && w_scale.is_contiguous(),
                "w_scale must be contiguous FP32 GPU tensor");

    const int64_t M = x_fp8.size(0);
    const int64_t K = x_fp8.size(1);
    const int64_t N = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == K && K % 256 == 0 && N % 32 == 0, "Shape mismatch for fp8_gemm_skinny_2n");
    TORCH_CHECK(M >= 1 && M <= 16, "fp8_gemm_skinny_2n supports 1 <= M <= 16, got M=", M);

    at::Tensor out = at::empty({M, N}, x_fp8.options().dtype(at::kBFloat16));
    hipStream_t stream = c10::hip::getCurrentHIPStream(x_fp8.get_device()).stream();
    hipLaunchKernelGGL(
        fused_fp8_gemm_skinny_2n_kernel,
        dim3(static_cast<uint32_t>(N / 32)), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
        x_scale.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        M, N, K
    );
    return out;
}

}  // namespace

TORCH_LIBRARY(amdgpu_arch_fused, m) {
    m.def("rmsnorm(Tensor x, Tensor weight, float eps=1e-5, float weight_offset=0.0) -> Tensor");
    m.def("add_rmsnorm(Tensor x, Tensor(a!) residual, Tensor weight, float eps=1e-5, float weight_offset=0.0) -> Tensor");
    m.def("swiglu(Tensor gate_up) -> Tensor");
    m.def("geglu(Tensor gate_up) -> Tensor");
    m.def("rope_kv_write(Tensor qkv, Tensor cos, Tensor sin, Tensor(a!) k_cache, Tensor(b!) v_cache, int pos_offset, int num_heads_q, int num_heads_kv, int head_dim, float k_scale=1.0, float v_scale=1.0, Tensor? qkv_bias=None, Tensor? q_norm_w=None, Tensor? k_norm_w=None, float qk_norm_eps=1e-6, float qk_norm_weight_offset=0.0) -> Tensor");
    m.def("fp8_linear_gemv(Tensor x, Tensor w_fp8, Tensor w_scale) -> Tensor");
    m.def("dynamic_fp8_quant(Tensor x) -> (Tensor, Tensor)");
    m.def("rmsnorm_fp8_quant(Tensor x, Tensor weight, float eps=1e-5, float weight_offset=0.0) -> (Tensor, Tensor)");
    m.def("add_rmsnorm_fp8_quant(Tensor x, Tensor(a!) residual, Tensor weight, float eps=1e-5, float weight_offset=0.0) -> (Tensor, Tensor)");
    m.def("swiglu_fp8_quant(Tensor gate_up) -> (Tensor, Tensor)");
    m.def("geglu_fp8_quant(Tensor gate_up) -> (Tensor, Tensor)");
    m.def("fp8_gemm_skinny(Tensor x_fp8, Tensor x_scale, Tensor w_fp8, Tensor w_scale) -> Tensor");
    m.def("fp8_gemm_skinny_splitk(Tensor x_fp8, Tensor x_scale, Tensor w_fp8, Tensor w_scale, int split_k=4) -> Tensor");
    m.def("splitk_reduce_add_rmsnorm_fp8_quant(Tensor partials, Tensor(a!) residual, Tensor weight, float eps=1e-5) -> (Tensor, Tensor)");
    m.def("splitk_reduce_add_rmsnorm(Tensor partials, Tensor(a!) residual, Tensor weight, float eps=1e-5) -> Tensor");
    m.def("fp8_gemm_skinny_2n(Tensor x_fp8, Tensor x_scale, Tensor w_fp8, Tensor w_scale) -> Tensor");
    m.def("bhsd_transpose_fp8_quant(Tensor x) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(amdgpu_arch_fused, CUDA, m) {
    m.impl("rmsnorm", &fused_rmsnorm_cuda);
    m.impl("add_rmsnorm", &fused_add_rmsnorm_cuda);
    m.impl("swiglu", &fused_swiglu_cuda);
    m.impl("geglu", &fused_geglu_cuda);
    m.impl("rope_kv_write", &fused_rope_kv_write_cuda);
    m.impl("fp8_linear_gemv", &fused_fp8_linear_gemv_cuda);
    m.impl("dynamic_fp8_quant", &fused_dynamic_fp8_quant_cuda);
    m.impl("rmsnorm_fp8_quant", &fused_rmsnorm_fp8_quant_cuda);
    m.impl("add_rmsnorm_fp8_quant", &fused_add_rmsnorm_fp8_quant_cuda);
    m.impl("swiglu_fp8_quant", &fused_swiglu_fp8_quant_cuda);
    m.impl("geglu_fp8_quant", &fused_geglu_fp8_quant_cuda);
    m.impl("fp8_gemm_skinny", &fused_fp8_gemm_skinny_cuda);
    m.impl("fp8_gemm_skinny_splitk", &fused_fp8_gemm_skinny_splitk_cuda);
    m.impl("splitk_reduce_add_rmsnorm_fp8_quant", &fused_splitk_reduce_add_rmsnorm_fp8_quant_cuda);
    m.impl("splitk_reduce_add_rmsnorm", &fused_splitk_reduce_add_rmsnorm_cuda);
    m.impl("fp8_gemm_skinny_2n", &fused_fp8_gemm_skinny_2n_cuda);
    m.impl("bhsd_transpose_fp8_quant", &fused_bhsd_transpose_fp8_quant_cuda);
}
