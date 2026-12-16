#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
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
    float eps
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
            float y = bf16_to_f32(sp[k]) * rstd * bf16_to_f32(wp[k]);
            op[k] = f32_to_bf16(y);
        }
        out_vec[idx] = ov;
    }
}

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
            float silu = g / (1.0f + __expf(-g));
            op[k] = f32_to_bf16(silu * u);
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
    float inv_v_scale
) {
    const int64_t bs = blockIdx.x;
    const int64_t b = bs / seq_q;
    const int64_t s = bs % seq_q;
    const int64_t h = blockIdx.y;
    const int tid = threadIdx.x;
    const int half_d = static_cast<int>(head_dim >> 1);
    if (tid >= half_d) return;

    const int64_t pos = pos_offset + s;
    const float c0 = cos_tab[pos * head_dim + tid];
    const float s0 = sin_tab[pos * head_dim + tid];
    const float c1 = cos_tab[pos * head_dim + tid + half_d];
    const float s1 = sin_tab[pos * head_dim + tid + half_d];

    const int64_t qkv_stride = (num_heads_q + 2 * num_heads_kv) * head_dim;
    const uint16_t* row_qkv = qkv + bs * qkv_stride;

    if (h < num_heads_q) {
        const uint16_t* q_in = row_qkv + h * head_dim;
        float x0 = bf16_to_f32(q_in[tid]);
        float x1 = bf16_to_f32(q_in[tid + half_d]);
        float r0 = x0 * c0 - x1 * s0;
        float r1 = x1 * c1 + x0 * s1;
        uint16_t* q_dst = q_out + ((b * num_heads_q + h) * seq_q + s) * head_dim;
        q_dst[tid] = f32_to_bf16(r0);
        q_dst[tid + half_d] = f32_to_bf16(r1);
    } else {
        const int64_t h_kv = h - num_heads_q;
        const uint16_t* k_in = row_qkv + (num_heads_q + h_kv) * head_dim;
        const uint16_t* v_in = row_qkv + (num_heads_q + num_heads_kv + h_kv) * head_dim;

        float k0 = bf16_to_f32(k_in[tid]);
        float k1 = bf16_to_f32(k_in[tid + half_d]);
        float rk0 = k0 * c0 - k1 * s0;
        float rk1 = k1 * c1 + k0 * s1;
        float v0 = bf16_to_f32(v_in[tid]);
        float v1 = bf16_to_f32(v_in[tid + half_d]);

        const int64_t cache_off = ((b * num_heads_kv + h_kv) * max_len + pos) * head_dim;
        if (KV_FP8) {
            uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache) + cache_off;
            uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache) + cache_off;
            kc[tid] = f32_to_fp8_fnuz(rk0, inv_k_scale);
            kc[tid + half_d] = f32_to_fp8_fnuz(rk1, inv_k_scale);
            vc[tid] = f32_to_fp8_fnuz(v0, inv_v_scale);
            vc[tid + half_d] = f32_to_fp8_fnuz(v1, inv_v_scale);
        } else {
            uint16_t* kc = reinterpret_cast<uint16_t*>(k_cache) + cache_off;
            uint16_t* vc = reinterpret_cast<uint16_t*>(v_cache) + cache_off;
            kc[tid] = f32_to_bf16(rk0);
            kc[tid + half_d] = f32_to_bf16(rk1);
            vc[tid] = f32_to_bf16(v0);
            vc[tid + half_d] = f32_to_bf16(v1);
        }
    }
}

at::Tensor fused_rmsnorm_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps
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
        static_cast<float>(eps)
    );
    return out;
}

at::Tensor fused_add_rmsnorm_cuda(
    const at::Tensor& x,
    at::Tensor residual,
    const at::Tensor& weight,
    double eps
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
        static_cast<float>(eps)
    );
    return out;
}

at::Tensor fused_swiglu_cuda(const at::Tensor& gate_up) {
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
        fused_swiglu_kernel,
        dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(gu_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        inter_dim
    );
    return out;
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
    double v_scale
) {
    TORCH_CHECK(qkv.dim() == 3 && qkv.scalar_type() == at::kBFloat16, "qkv must be [B, S, D_tot] BF16");
    TORCH_CHECK(cos_tab.scalar_type() == at::kFloat && sin_tab.scalar_type() == at::kFloat, "cos/sin must be FP32");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4, "k_cache/v_cache must be [B, H_kv, max_len, D]");
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "head_dim must be 64 or 128");

    at::Tensor qkv_c = qkv.is_contiguous() ? qkv : qkv.contiguous();
    const int64_t batch = qkv_c.size(0);
    const int64_t seq_q = qkv_c.size(1);
    const int64_t max_len = k_cache.size(2);
    at::Tensor q_out = at::empty({batch, num_heads_q, seq_q, head_dim}, qkv_c.options());

    hipStream_t stream = c10::hip::getCurrentHIPStream(qkv.get_device()).stream();
    dim3 grid(static_cast<uint32_t>(batch * seq_q), static_cast<uint32_t>(num_heads_q + num_heads_kv));
    dim3 block(64);
    const float inv_k = 1.0f / static_cast<float>(k_scale);
    const float inv_v = 1.0f / static_cast<float>(v_scale);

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
            inv_k, inv_v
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
            inv_k, inv_v
        );
    }
    return q_out;
}

}  // namespace

TORCH_LIBRARY(amdgpu_arch_fused, m) {
    m.def("rmsnorm(Tensor x, Tensor weight, float eps=1e-5) -> Tensor");
    m.def("add_rmsnorm(Tensor x, Tensor(a!) residual, Tensor weight, float eps=1e-5) -> Tensor");
    m.def("swiglu(Tensor gate_up) -> Tensor");
    m.def("rope_kv_write(Tensor qkv, Tensor cos, Tensor sin, Tensor(a!) k_cache, Tensor(b!) v_cache, int pos_offset, int num_heads_q, int num_heads_kv, int head_dim, float k_scale=1.0, float v_scale=1.0) -> Tensor");
}

TORCH_LIBRARY_IMPL(amdgpu_arch_fused, CUDA, m) {
    m.impl("rmsnorm", &fused_rmsnorm_cuda);
    m.impl("add_rmsnorm", &fused_add_rmsnorm_cuda);
    m.impl("swiglu", &fused_swiglu_cuda);
    m.impl("rope_kv_write", &fused_rope_kv_write_cuda);
}
