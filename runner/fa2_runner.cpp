#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define HIP_CHECK(call)                                                               \
    do {                                                                              \
        hipError_t err__ = (call);                                                    \
        if (err__ != hipSuccess) {                                                    \
            std::cerr << "HIP error at " << __FILE__ << ":" << __LINE__ << ": "       \
                      << hipGetErrorString(err__) << " (" << static_cast<int>(err__)  \
                      << ")\n";                                                       \
            std::exit(EXIT_FAILURE);                                                  \
        }                                                                             \
    } while (0)

struct Bf16 {
    uint16_t bits;
    __host__ __device__ Bf16() : bits(0) {}
    __host__ __device__ explicit Bf16(uint16_t b) : bits(b) {}
    static inline Bf16 fromFloat(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        uint32_t lsb = (u >> 16) & 1u;
        uint32_t rounding_bias = 0x7fffu + lsb;
        u += rounding_bias;
        return Bf16(static_cast<uint16_t>(u >> 16));
    }
    __host__ __device__ operator float() const {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }
};

struct Fp8E4M3Fnuz {
    uint8_t bits;
    __host__ __device__ Fp8E4M3Fnuz() : bits(0) {}
    __host__ __device__ explicit Fp8E4M3Fnuz(uint8_t b) : bits(b) {}
    static inline Fp8E4M3Fnuz fromFloat(float f) {
        if (std::isnan(f)) return Fp8E4M3Fnuz(0x80);
        if (f == 0.0f) return Fp8E4M3Fnuz(0x00);
        uint8_t sign = (f < 0.0f) ? 0x80 : 0x00;
        float af = std::fabs(f);
        if (af >= 240.0f) return Fp8E4M3Fnuz(static_cast<uint8_t>(sign | 0x7F));
        int exp_unbiased = 0;
        float m_norm = std::frexp(af, &exp_unbiased);
        int be = (exp_unbiased - 1) + 8;
        if (be >= 1) {
            float frac = 2.0f * m_norm - 1.0f;
            int mant = static_cast<int>(std::nearbyint(frac * 8.0f));
            if (mant >= 8) {
                mant = 0;
                be += 1;
            }
            if (be > 15) return Fp8E4M3Fnuz(static_cast<uint8_t>(sign | 0x7F));
            return Fp8E4M3Fnuz(static_cast<uint8_t>(sign | (be << 3) | mant));
        }
        int mant = static_cast<int>(std::nearbyint(af * 1024.0f));
        if (mant >= 8) return Fp8E4M3Fnuz(static_cast<uint8_t>(sign | (1 << 3)));
        if (mant == 0) return Fp8E4M3Fnuz(0x00);
        return Fp8E4M3Fnuz(static_cast<uint8_t>(sign | mant));
    }
    __host__ __device__ operator float() const {
        if (bits == 0x80) return std::numeric_limits<float>::quiet_NaN();
        if (bits == 0x00) return 0.0f;
        float sign = (bits & 0x80) ? -1.0f : 1.0f;
        int exp = (bits >> 3) & 0xF;
        int mant = bits & 0x7;
        if (exp == 0) {
            return sign * static_cast<float>(mant) * (1.0f / 1024.0f);
        }
        return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 8);
    }
};

struct alignas(8) Fa2KernArgs {
    void* q;
    void* k;
    void* v;
    void* o;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    float scale_log2e;
    uint32_t causal;
    uint32_t window_size;
    uint32_t causal_offset;
    float softcap_log2e;
    float two_over_softcap;
};
static_assert(sizeof(Fa2KernArgs) == 72, "Fa2KernArgs must be 72 bytes");

static inline float elemToFloat(uint16_t bits, bool is_bf16) {
    if (is_bf16) {
        return static_cast<float>(Bf16(bits));
    }
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

static inline uint16_t floatToElem(float f, bool is_bf16) {
    if (is_bf16) {
        return Bf16::fromFloat(f).bits;
    }
    __half h = __float2half(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

int main(int argc, char** argv) {
    if (argc < 12) {
        std::cerr << "Usage: " << argv[0]
                  << " <coPath> <kernelName> <B> <H_q> <H_kv> <S_q> <S_kv> <D>"
                  << " <block_r> <causal> <dtype:fp16|bf16> [warmup=5] [iters=20] [validate=1]\n";
        return EXIT_FAILURE;
    }

    const std::string co_path = argv[1];
    const std::string kernel_name = argv[2];
    const uint32_t B = static_cast<uint32_t>(std::stoul(argv[3]));
    const uint32_t H_q = static_cast<uint32_t>(std::stoul(argv[4]));
    const uint32_t H_kv = static_cast<uint32_t>(std::stoul(argv[5]));
    const uint32_t S_q = static_cast<uint32_t>(std::stoul(argv[6]));
    const uint32_t S_kv = static_cast<uint32_t>(std::stoul(argv[7]));
    const uint32_t D = static_cast<uint32_t>(std::stoul(argv[8]));
    const uint32_t block_r = static_cast<uint32_t>(std::stoul(argv[9]));
    const uint32_t causal = static_cast<uint32_t>(std::stoul(argv[10]));
    const std::string dtype_str = argv[11];
    const int warmup = (argc > 12) ? std::stoi(argv[12]) : 5;
    const int iters = (argc > 13) ? std::stoi(argv[13]) : 20;
    const int validate = (argc > 14) ? std::stoi(argv[14]) : 1;

    if (dtype_str != "fp16" && dtype_str != "bf16" && dtype_str != "fp8") {
        std::cerr << "Unsupported dtype: " << dtype_str << " (expected fp16, bf16, or fp8)\n";
        return EXIT_FAILURE;
    }
    if (H_q % H_kv != 0) {
        std::cerr << "H_q (" << H_q << ") must be divisible by H_kv (" << H_kv << ")\n";
        return EXIT_FAILURE;
    }
    if (block_r == 0 || block_r % 16 != 0) {
        std::cerr << "block_r (" << block_r << ") must be a positive multiple of 16\n";
        return EXIT_FAILURE;
    }

    const bool is_bf16 = (dtype_str == "bf16");
    const bool is_fp8 = (dtype_str == "fp8");
    const size_t in_elem_bytes = is_fp8 ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t q_elems = static_cast<size_t>(B) * H_q * S_q * D;
    const size_t kv_elems = static_cast<size_t>(B) * H_kv * S_kv * D;
    const size_t o_elems = q_elems;

    std::vector<uint8_t> h_q_raw(q_elems * in_elem_bytes);
    std::vector<uint8_t> h_k_raw(kv_elems * in_elem_bytes);
    std::vector<uint8_t> h_v_raw(kv_elems * in_elem_bytes);
    std::vector<uint16_t> h_o(o_elems, 0);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto fill_buf = [&](std::vector<uint8_t>& buf, size_t count) {
        if (is_fp8) {
            for (size_t i = 0; i < count; ++i) {
                buf[i] = Fp8E4M3Fnuz::fromFloat(dist(rng)).bits;
            }
        } else {
            uint16_t* ptr = reinterpret_cast<uint16_t*>(buf.data());
            for (size_t i = 0; i < count; ++i) {
                ptr[i] = floatToElem(dist(rng), is_bf16);
            }
        }
    };
    fill_buf(h_q_raw, q_elems);
    fill_buf(h_k_raw, kv_elems);
    fill_buf(h_v_raw, kv_elems);

    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    HIP_CHECK(hipMalloc(&d_q, q_elems * in_elem_bytes));
    HIP_CHECK(hipMalloc(&d_k, kv_elems * in_elem_bytes));
    HIP_CHECK(hipMalloc(&d_v, kv_elems * in_elem_bytes));
    HIP_CHECK(hipMalloc(&d_o, o_elems * sizeof(uint16_t)));

    HIP_CHECK(hipMemcpy(d_q, h_q_raw.data(), q_elems * in_elem_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k_raw.data(), kv_elems * in_elem_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v_raw.data(), kv_elems * in_elem_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_o, 0, o_elems * sizeof(uint16_t)));

    hipModule_t module = nullptr;
    hipFunction_t func = nullptr;
    HIP_CHECK(hipModuleLoad(&module, co_path.c_str()));
    HIP_CHECK(hipModuleGetFunction(&func, module, kernel_name.c_str()));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float log2e = 1.4426950408889634f;
    Fa2KernArgs args{
        d_q,
        d_k,
        d_v,
        d_o,
        S_q,
        S_kv,
        H_q,
        H_kv,
        scale * log2e,
        causal,
        0,
        0,
        0.0f,
        0.0f,
    };

    size_t args_size = sizeof(args);
    void* config[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &args_size,
        HIP_LAUNCH_PARAM_END
    };

    const uint32_t grid_x = H_q;
    const uint32_t grid_y = B;
    const uint32_t grid_z = (S_q + block_r - 1) / block_r;
    const uint32_t block_x = (block_r / 16) * 64;

    double max_err = 0.0;
    size_t mismatches = 0;

    if (validate != 0) {
        HIP_CHECK(hipModuleLaunchKernel(
            func, grid_x, grid_y, grid_z, block_x, 1, 1, 0, nullptr, nullptr, config));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_o.data(), d_o, o_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

        const uint32_t gqa_ratio = H_q / H_kv;
        const float atol = is_fp8 ? 5e-2f : (is_bf16 ? 2e-2f : 5e-3f);
        const float rtol = is_fp8 ? 5e-2f : (is_bf16 ? 2e-2f : 5e-3f);

        auto read_in = [&](const std::vector<uint8_t>& buf, size_t idx) -> float {
            if (is_fp8) {
                return static_cast<float>(Fp8E4M3Fnuz(buf[idx]));
            }
            const uint16_t* ptr = reinterpret_cast<const uint16_t*>(buf.data());
            return elemToFloat(ptr[idx], is_bf16);
        };

        std::vector<float> ref_o(o_elems, 0.0f);

#pragma omp parallel for collapse(3) schedule(dynamic, 1)
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t hq = 0; hq < H_q; ++hq) {
                for (uint32_t q_idx = 0; q_idx < S_q; ++q_idx) {
                    const uint32_t hkv = hq / gqa_ratio;
                    const size_t q_base =
                        ((static_cast<size_t>(b) * H_q + hq) * S_q + q_idx) * D;
                    const size_t kv_head_base =
                        (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;

                    std::vector<float> scores(S_kv, -std::numeric_limits<float>::infinity());
                    float max_score = -std::numeric_limits<float>::infinity();

                    const uint32_t max_k = causal ? std::min(S_kv, q_idx + 1) : S_kv;
                    for (uint32_t k_idx = 0; k_idx < max_k; ++k_idx) {
                        const size_t k_base = kv_head_base + static_cast<size_t>(k_idx) * D;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < D; ++d) {
                            dot += read_in(h_q_raw, q_base + d) *
                                   read_in(h_k_raw, k_base + d);
                        }
                        const float s = dot * scale;
                        scores[k_idx] = s;
                        if (s > max_score) max_score = s;
                    }

                    double sum_exp = 0.0;
                    for (uint32_t k_idx = 0; k_idx < max_k; ++k_idx) {
                        const float p = std::exp(scores[k_idx] - max_score);
                        scores[k_idx] = p;
                        sum_exp += static_cast<double>(p);
                    }

                    const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (uint32_t k_idx = 0; k_idx < max_k; ++k_idx) {
                            const size_t v_idx = kv_head_base + static_cast<size_t>(k_idx) * D + d;
                            acc += static_cast<double>(scores[k_idx] * inv_sum) *
                                   static_cast<double>(read_in(h_v_raw, v_idx));
                        }
                        ref_o[q_base + d] = static_cast<float>(acc);
                    }
                }
            }
        }

        size_t printed = 0;
        for (size_t i = 0; i < o_elems; ++i) {
            const float gpu_val = elemToFloat(h_o[i], is_bf16);
            const float ref_val = ref_o[i];
            const double err = std::abs(static_cast<double>(gpu_val) - static_cast<double>(ref_val));
            if (err > max_err) max_err = err;
            const double tol = static_cast<double>(atol) + static_cast<double>(rtol) * std::abs(static_cast<double>(ref_val));
            if (!std::isfinite(gpu_val) || err > tol) {
                if (printed < 8) {
                    const uint32_t d = static_cast<uint32_t>(i % D);
                    const uint32_t q_idx = static_cast<uint32_t>((i / D) % S_q);
                    const uint32_t hq = static_cast<uint32_t>((i / (D * S_q)) % H_q);
                    const uint32_t b = static_cast<uint32_t>(i / (D * S_q * H_q));
                    std::cerr << "  mismatch[" << printed << "] (b=" << b << ", hq=" << hq
                              << ", q=" << q_idx << ", d=" << d << "): gpu=" << gpu_val
                              << " ref=" << ref_val << " err=" << err << "\n";
                    ++printed;
                }
                ++mismatches;
            }
        }
    }

    for (int i = 0; i < warmup; ++i) {
        HIP_CHECK(hipModuleLaunchKernel(
            func, grid_x, grid_y, grid_z, block_x, 1, 1, 0, nullptr, nullptr, config));
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start_ev = nullptr, stop_ev = nullptr;
    HIP_CHECK(hipEventCreate(&start_ev));
    HIP_CHECK(hipEventCreate(&stop_ev));

    HIP_CHECK(hipEventRecord(start_ev, nullptr));
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipModuleLaunchKernel(
            func, grid_x, grid_y, grid_z, block_x, 1, 1, 0, nullptr, nullptr, config));
    }
    HIP_CHECK(hipEventRecord(stop_ev, nullptr));
    HIP_CHECK(hipEventSynchronize(stop_ev));

    float total_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&total_ms, start_ev, stop_ev));
    const double avg_ms = (iters > 0) ? (static_cast<double>(total_ms) / iters) : 0.0;

    double valid_pairs = 0.0;
    if (causal != 0) {
        for (uint32_t q_idx = 0; q_idx < S_q; ++q_idx) {
            valid_pairs += static_cast<double>(std::min(q_idx + 1, S_kv));
        }
    } else {
        valid_pairs = static_cast<double>(S_q) * static_cast<double>(S_kv);
    }
    const double flops = 4.0 * static_cast<double>(B) * static_cast<double>(H_q) * valid_pairs * static_cast<double>(D);
    const double tflops = (avg_ms > 0.0) ? (flops / (avg_ms * 1e-3) / 1e12) : 0.0;

    std::cout << "B=" << B << " H_q=" << H_q << " H_kv=" << H_kv
              << " S_q=" << S_q << " S_kv=" << S_kv << " D=" << D
              << " causal=" << causal << " dtype=" << dtype_str
              << " ms=" << avg_ms << " tflops=" << tflops
              << " max_err=" << max_err << " mismatches=" << mismatches
              << " status=" << ((validate == 0 || mismatches == 0) ? "PASS" : "FAIL")
              << "\n";

    HIP_CHECK(hipEventDestroy(start_ev));
    HIP_CHECK(hipEventDestroy(stop_ev));
    HIP_CHECK(hipModuleUnload(module));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_o));

    return (validate != 0 && mismatches > 0) ? EXIT_FAILURE : EXIT_SUCCESS;
}
