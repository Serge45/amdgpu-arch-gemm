#include <torch/extension.h>
#include <ATen/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_bfloat16.h>

#include "arch_traits.cuh"

#if AMDGPU_ARCH_HAS_FP8_WMMA

namespace {

using WmmaOperand = int __attribute__((ext_vector_type(2)));
using WmmaAccumulator = float __attribute__((ext_vector_type(8)));

template <bool Split>
__global__ void skinny_wmma(
    const uint32_t* x, const uint32_t* weight, const float* xs, const float* ws,
    void* out, int m, int n, int k_words, int split_tiles
) {
    constexpr int kWave = 32;
    const int lane = threadIdx.x % kWave;
    const int col = (blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave) * 16 + lane % 16;
    const int input_row = lane % 16;
    const int row_base = (lane / 16) * 8;
    const int lane_group = lane / 16;
    const int k_tiles = k_words / 4;
    const int begin = blockIdx.y * split_tiles;
    const int end = min(k_tiles, begin + split_tiles);
    if (col - lane % 16 >= n) return;

    WmmaAccumulator acc = {};
    #pragma unroll 4
    for (int t = begin; t < end; ++t) {
        const int offset = 4 * t + lane_group;
        WmmaOperand a = {}, b = {};
        if (input_row < m) {
            const uint32_t* p = x + input_row * k_words + offset;
            a = WmmaOperand{static_cast<int>(p[0]), static_cast<int>(p[2])};
        }
        if (col < n) {
            const uint32_t* p = weight + static_cast<int64_t>(col) * k_words + offset;
            b = WmmaOperand{static_cast<int>(p[0]), static_cast<int>(p[2])};
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
    }
    if (col < n) {
        const float w_scale = ws[col];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = row_base + i;
            if (row < m) {
                const float value = acc[i] * xs[row] * w_scale;
                if constexpr (Split) {
                    static_cast<float*>(out)[(static_cast<int64_t>(blockIdx.y) * m + row) * n + col] = value;
                } else {
                    static_cast<hip_bfloat16*>(out)[row * n + col] = hip_bfloat16(value);
                }
            }
        }
    }
}

__global__ void combine_wmma(const float* partials, hip_bfloat16* output, int samples, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= samples) return;
    float accum = 0;
    for (int s = 0; s < splits; ++s) accum += partials[s * samples + i];
    output[i] = hip_bfloat16(accum);
}

at::Tensor fp8_skinny_wmma(
    const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
    int64_t splits, bool return_partials
) {
    TORCH_CHECK(x.is_cuda() && xs.device() == x.device() && w.device() == x.device() &&
                ws.device() == x.device(), "all operands must be on the same ROCm device");
    TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn && w.scalar_type() == x.scalar_type() &&
                xs.scalar_type() == at::kFloat && ws.scalar_type() == at::kFloat,
                "expected OCP FP8 matrices and FP32 scales");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) &&
                x.size(0) >= 1 && x.size(0) <= 16 && w.size(0) > 0 &&
                x.size(1) > 0 && x.size(1) % 16 == 0 &&
                xs.numel() == x.size(0) && ws.numel() == w.size(0),
                "expected [1..16,K] activation, [N,K] weight, and row scales with K divisible by 16");
    TORCH_CHECK(splits >= 1 && splits <= 32, "split_k must be in [1,32]");
    const at::DeviceGuard guard(x.device());
    const int m = x.size(0), n = w.size(0), k = x.size(1);
    // Clone tensor views whose byte offsets do not align with packed FP8 loads.
    auto a = x.contiguous(), b = w.contiguous(), a_scale = xs.contiguous(), b_scale = ws.contiguous();
    if (reinterpret_cast<uintptr_t>(a.data_ptr()) % alignof(uint32_t)) a = a.clone();
    if (reinterpret_cast<uintptr_t>(b.data_ptr()) % alignof(uint32_t)) b = b.clone();
    const bool split = return_partials || splits > 1;
    auto result = split ? at::empty({splits, m, n}, x.options().dtype(at::kFloat))
                        : at::empty({m, n}, x.options().dtype(at::kBFloat16));
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const auto fn = split ? skinny_wmma<true> : skinny_wmma<false>;
    hipLaunchKernelGGL(fn, dim3((n + 63) / 64, splits), dim3(128), 0, stream,
                       static_cast<const uint32_t*>(a.data_ptr()),
                       static_cast<const uint32_t*>(b.data_ptr()),
                       a_scale.data_ptr<float>(), b_scale.data_ptr<float>(),
                       result.data_ptr(), m, n, k / 4, static_cast<int>((k / 16 + splits - 1) / splits));
    if (split && !return_partials) {
        at::Tensor output = at::empty({m, n}, x.options().dtype(at::kBFloat16));
        hipLaunchKernelGGL(combine_wmma, dim3((m * n + 255) / 256), dim3(256), 0, stream,
                           result.data_ptr<float>(), static_cast<hip_bfloat16*>(output.data_ptr()),
                           m * n, static_cast<int>(splits));
        result = output;
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, hipGetErrorString(error));
    return result;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(amdgpu_arch_fused, m) {
    m.def("fp8_skinny_wmma(Tensor x, Tensor xs, Tensor w, Tensor ws, int splits, bool return_partials) -> Tensor");
}

TORCH_LIBRARY_IMPL(amdgpu_arch_fused, CUDA, m) {
    m.impl("fp8_skinny_wmma", &fp8_skinny_wmma);
}

#endif
