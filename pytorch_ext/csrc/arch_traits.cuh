#pragma once

#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>

#include <cstdint>

namespace amdgpu_arch_traits {

#if defined(AMDGPU_ARCH_FP8_FNUZ_MODE)
#define AMDGPU_ARCH_FP8_FNUZ AMDGPU_ARCH_FP8_FNUZ_MODE
#elif defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__)
#define AMDGPU_ARCH_FP8_FNUZ 1
#else
#define AMDGPU_ARCH_FP8_FNUZ 0
#endif

#if AMDGPU_ARCH_FP8_FNUZ
constexpr float kFp8Max = 240.0f;
constexpr __hip_fp8_interpretation_t kHipFp8Type = __HIP_E4M3_FNUZ;
inline const at::ScalarType kTorchFp8ScalarType = at::kFloat8_e4m3fnuz;
#else
constexpr float kFp8Max = 448.0f;
constexpr __hip_fp8_interpretation_t kHipFp8Type = __HIP_E4M3;
inline const at::ScalarType kTorchFp8ScalarType = at::kFloat8_e4m3fn;
#endif

#if defined(AMDGPU_ARCH_HAS_FP8_MFMA_MODE)
#define AMDGPU_ARCH_HAS_FP8_MFMA AMDGPU_ARCH_HAS_FP8_MFMA_MODE
#elif defined(__gfx942__)
#define AMDGPU_ARCH_HAS_FP8_MFMA 1
#else
#define AMDGPU_ARCH_HAS_FP8_MFMA 0
#endif

#if defined(AMDGPU_ARCH_HAS_FP8_WMMA_MODE)
#define AMDGPU_ARCH_HAS_FP8_WMMA AMDGPU_ARCH_HAS_FP8_WMMA_MODE
#elif defined(__gfx1200__) || defined(__gfx1201__)
#define AMDGPU_ARCH_HAS_FP8_WMMA 1
#else
#define AMDGPU_ARCH_HAS_FP8_WMMA 0
#endif

#if defined(AMDGPU_ARCH_WAVE_SIZE_MODE)
constexpr int kWaveSize = AMDGPU_ARCH_WAVE_SIZE_MODE;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1200__) || defined(__gfx1201__)
constexpr int kWaveSize = 32;
#else
constexpr int kWaveSize = 64;
#endif

__device__ __forceinline__ int wave_size() {
    return warpSize;
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
    const int ws = warpSize;
    for (int offset = ws >> 1; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, ws);
    }
    return v;
}

__device__ __forceinline__ float wave_reduce_max(float v) {
    const int ws = warpSize;
    for (int offset = ws >> 1; offset > 0; offset >>= 1) {
        float other = __shfl_xor(v, offset, ws);
        if (other > v) v = other;
    }
    return v;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_sum(float v) {
    const int tid = threadIdx.x;
    const int ws = warpSize;
    const int lane = tid % ws;
    const int wave = tid / ws;
    const int num_waves = BLOCK_SIZE / ws;
    v = wave_reduce_sum(v);
    __shared__ float smem[BLOCK_SIZE / 32];
    if (lane == 0) smem[wave] = v;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < (BLOCK_SIZE / 32); ++w) {
        if (w < num_waves) total += smem[w];
    }
    return total;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_max(float v) {
    const int tid = threadIdx.x;
    const int ws = warpSize;
    const int lane = tid % ws;
    const int wave = tid / ws;
    const int num_waves = BLOCK_SIZE / ws;
    v = wave_reduce_max(v);
    __shared__ float smem[BLOCK_SIZE / 32];
    if (lane == 0) smem[wave] = v;
    __syncthreads();
    float best = 0.0f;
    #pragma unroll
    for (int w = 0; w < (BLOCK_SIZE / 32); ++w) {
        if (w < num_waves) best = fmaxf(best, smem[w]);
    }
    return best;
}

__device__ __forceinline__ uint8_t f32_to_fp8_val(float val, float inv_scale) {
    float scaled = val * inv_scale;
    if (scaled > kFp8Max) scaled = kFp8Max;
    if (scaled < -kFp8Max) scaled = -kFp8Max;
    return static_cast<uint8_t>(__hip_cvt_float_to_fp8(scaled, __HIP_SATFINITE, kHipFp8Type));
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t b2) {
    __half2_raw h2 = __hip_cvt_fp8x2_to_halfraw2(b2, kHipFp8Type);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

}  // namespace amdgpu_arch_traits
