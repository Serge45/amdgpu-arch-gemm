#include <torch/extension.h>
#include <ATen/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int kWave = 32;
constexpr int kBlock = 128;

__device__ __forceinline__ unsigned awq_nibble(uint32_t packed, int col) {
    const int offset = (col & 7) / 2 + ((col & 1) * 4);
    return (packed >> (offset * 4)) & 15;
}

__global__ void repack_awq(
    const uint32_t* qweight, const uint32_t* qzeros, uint32_t* weight,
    uint8_t* zeros, int k, int n, int groups
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int width = k / 8;
    if (i < static_cast<int64_t>(width) * n) {
        const int col = i / width;
        const int k_base = (i % width) * 8;
        uint32_t word = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto w = qweight[static_cast<int64_t>(k_base + j) * (n / 8) + col / 8];
            word |= awq_nibble(w, col) << (j * 4);
        }
        weight[i] = word;
    }
    if (i < static_cast<int64_t>(n) * groups) {
        const int col = i / groups;
        const int group = i % groups;
        zeros[i] = awq_nibble(qzeros[static_cast<int64_t>(group) * (n / 8) + col / 8], col);
    }
}

template <typename T, int FixedM>
__global__ void fused_w4a16_gemv_kernel(
    const T* x, const uint32_t* w, const uint8_t* zero, const __half* scale,
    const T* bias, T* output, int m, int n, int k, int group_size
) {
    const int lane = threadIdx.x % kWave;
    const int col = blockIdx.x * (kBlock / kWave) + threadIdx.x / kWave;
    if (col >= n) return;
    const int rows = FixedM > 0 ? FixedM : m;
    const int groups = k / group_size;
    const int words = k / 8;
    const int group_words = group_size / 8;
    float accum[FixedM > 0 ? FixedM : 8] = {};
    for (int i = lane; i < words; i += kWave) {
        const uint32_t word = w[static_cast<int64_t>(col) * words + i];
        const int64_t meta = static_cast<int64_t>(col) * groups + i / group_words;
        const int z = zero[meta];
        const float s = static_cast<float>(scale[meta]);
        float unpacked[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) unpacked[j] = static_cast<float>(static_cast<int>((word >> (4 * j)) & 15) - z) * s;
        for (int row = 0; row < rows; ++row) {
            const T* x_word = x + row * k + i * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) accum[row] = fmaf(static_cast<float>(x_word[j]), unpacked[j], accum[row]);
        }
    }
    for (int row = 0; row < rows; ++row) {
        float sum = accum[row];
        #pragma unroll
        for (int d = kWave / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d, kWave);
        if (lane == 0) output[row * n + col] = T(sum + (bias ? static_cast<float>(bias[col]) : 0.0f));
    }
}

template <typename T>
__global__ void unpack_dense(
    const uint32_t* w, const uint8_t* zero, const __half* scale, T* dense,
    int64_t words, int group_words
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const uint32_t word = w[i];
    const int z = zero[i / group_words];
    const float s = static_cast<float>(scale[i / group_words]);
    #pragma unroll
    for (int j = 0; j < 8; ++j) dense[i * 8 + j] = T(static_cast<float>(static_cast<int>((word >> (4 * j)) & 15) - z) * s);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> pack_awq(
    const at::Tensor& w, const at::Tensor& zeros, const at::Tensor& scales
) {
    TORCH_CHECK(w.is_cuda() && w.device() == zeros.device() && w.device() == scales.device(),
                "AWQ weights, zeros, and scales must share a ROCm device");
    TORCH_CHECK(w.dim() == 2 && zeros.dim() == 2 && scales.dim() == 2 &&
                w.scalar_type() == at::kInt && zeros.scalar_type() == at::kInt &&
                scales.scalar_type() == at::kHalf, "expected AWQ GEMM int32 weights/zeros and FP16 scales");
    const int k = w.size(0), n = scales.size(1), groups = scales.size(0);
    TORCH_CHECK(k > 0 && n > 0 && groups > 0 && n % 8 == 0 && k % groups == 0 &&
                (k / groups) % 8 == 0 && w.size(1) == n / 8 && zeros.size(0) == groups &&
                zeros.size(1) == n / 8, "invalid AWQ GEMM shapes");
    const at::DeviceGuard guard(w.device());
    auto in = w.contiguous(), z_in = zeros.contiguous();
    auto packed = at::empty({n, k / 8}, w.options());
    auto z = at::empty({n, groups}, w.options().dtype(at::kByte));
    auto scale = scales.t().contiguous();
    auto stream = c10::hip::getCurrentHIPStream(w.get_device()).stream();
    hipLaunchKernelGGL(repack_awq, dim3((packed.numel() + 255) / 256), dim3(256), 0, stream,
                       static_cast<const uint32_t*>(in.data_ptr()), static_cast<const uint32_t*>(z_in.data_ptr()),
                       static_cast<uint32_t*>(packed.data_ptr()), z.data_ptr<uint8_t>(), k, n, groups);
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, hipGetErrorString(error));
    return {packed, z, scale};
}

template <typename T>
at::Tensor launch_linear(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& zero, const at::Tensor& scale,
    const std::optional<at::Tensor>& bias, int k, int n, int group_size
) {
    auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const auto* w_ptr = static_cast<const uint32_t*>(w.data_ptr());
    const auto* s_ptr = static_cast<const __half*>(scale.data_ptr());
    const int64_t m = x.numel() / k;
    at::Tensor result;
    if (m > 8) {
        auto dense = at::empty({n, k}, x.options());
        hipLaunchKernelGGL(unpack_dense<T>, dim3((w.numel() + 255) / 256), dim3(256), 0, stream,
                           w_ptr, zero.data_ptr<uint8_t>(), s_ptr, static_cast<T*>(dense.data_ptr()),
                           w.numel(), group_size / 8);
        result = at::linear(x, dense, bias);
    } else {
        auto shape = x.sizes().vec();
        shape.back() = n;
        result = at::empty(shape, x.options());
        if (m == 0) return result;
        auto data = x.contiguous();
        at::Tensor bias_data = bias ? bias->contiguous() : at::Tensor();
        auto fn = m == 1 ? fused_w4a16_gemv_kernel<T, 1> : fused_w4a16_gemv_kernel<T, 0>;
        hipLaunchKernelGGL(fn, dim3((n + 3) / 4), dim3(kBlock), 0, stream,
                           static_cast<const T*>(data.data_ptr()), w_ptr, zero.data_ptr<uint8_t>(), s_ptr,
                           bias ? static_cast<const T*>(bias_data.data_ptr()) : nullptr,
                           static_cast<T*>(result.data_ptr()), static_cast<int>(m), n, k, group_size);
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, hipGetErrorString(error));
    return result;
}

at::Tensor w4a16(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& zero, const at::Tensor& scale,
    const std::optional<at::Tensor>& bias
) {
    TORCH_CHECK(x.is_cuda() && x.device() == w.device() && x.device() == zero.device() &&
                x.device() == scale.device(), "all W4A16 operands must share a ROCm device");
    TORCH_CHECK(x.dim() > 0 && w.dim() == 2 && scale.dim() == 2 && zero.sizes() == scale.sizes() &&
                w.scalar_type() == at::kInt && zero.scalar_type() == at::kByte &&
                scale.scalar_type() == at::kHalf && w.is_contiguous() && zero.is_contiguous() &&
                scale.is_contiguous(), "invalid packed W4A16 operands");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "W4A16 activation must be BF16 or FP16");
    const int k = x.size(-1), n = w.size(0), groups = scale.size(1);
    TORCH_CHECK(k > 0 && n > 0 && groups > 0 && k % groups == 0 && (k / groups) % 8 == 0 &&
                w.size(1) == k / 8 && scale.size(0) == n, "invalid W4A16 shapes");
    TORCH_CHECK(!bias || (bias->device() == x.device() && bias->dim() == 1 &&
                bias->size(0) == n && bias->scalar_type() == x.scalar_type()), "invalid W4A16 bias");
    const at::DeviceGuard guard(x.device());
    const auto fn = x.scalar_type() == at::kBFloat16 ? launch_linear<hip_bfloat16> : launch_linear<__half>;
    return fn(x, w, zero, scale, bias, k, n, k / groups);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(amdgpu_arch_fused, m) {
    m.def("pack_awq(Tensor w, Tensor zeros, Tensor scales) -> (Tensor, Tensor, Tensor)");
    m.def("w4a16(Tensor x, Tensor w, Tensor zeros, Tensor scales, Tensor? bias=None) -> Tensor");
}
TORCH_LIBRARY_IMPL(amdgpu_arch_fused, CUDA, m) {
    m.impl("pack_awq", &pack_awq);
    m.impl("w4a16", &w4a16);
}
