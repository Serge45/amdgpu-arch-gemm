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

struct alignas(8) FdSplitArgs {
    void* q;
    void* k;
    void* v;
    void* partial_o;
    void* partial_m;
    void* partial_l;
    uint32_t seq_kv;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    uint32_t num_splits;
    float scale_log2e;
    uint32_t pad;
};
static_assert(sizeof(FdSplitArgs) == 72, "FdSplitArgs must be 72 bytes");

struct alignas(8) FdReduceArgs {
    void* partial_o;
    void* partial_m;
    void* partial_l;
    void* o;
    uint32_t num_heads_q;
    uint32_t num_splits;
    uint32_t head_dim;
    uint32_t pad;
};
static_assert(sizeof(FdReduceArgs) == 48, "FdReduceArgs must be 48 bytes");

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
                  << " <coPath> <splitKernel> <reduceKernel> <B> <H_q> <H_kv> <S_kv> <D>"
                  << " <num_splits> <num_waves> <dtype:fp16|bf16> [warmup=10] [iters=50] [validate=1]\n";
        return EXIT_FAILURE;
    }

    const std::string co_path = argv[1];
    const std::string split_name = argv[2];
    const std::string reduce_name = argv[3];
    const uint32_t B = static_cast<uint32_t>(std::stoul(argv[4]));
    const uint32_t H_q = static_cast<uint32_t>(std::stoul(argv[5]));
    const uint32_t H_kv = static_cast<uint32_t>(std::stoul(argv[6]));
    const uint32_t S_kv = static_cast<uint32_t>(std::stoul(argv[7]));
    const uint32_t D = static_cast<uint32_t>(std::stoul(argv[8]));
    const uint32_t num_splits = static_cast<uint32_t>(std::stoul(argv[9]));
    const uint32_t num_waves = static_cast<uint32_t>(std::stoul(argv[10]));
    const std::string dtype_str = argv[11];
    const int warmup = (argc > 12) ? std::stoi(argv[12]) : 10;
    const int iters = (argc > 13) ? std::stoi(argv[13]) : 50;
    const int validate = (argc > 14) ? std::stoi(argv[14]) : 1;

    if (dtype_str != "fp16" && dtype_str != "bf16") {
        std::cerr << "Unsupported dtype: " << dtype_str << "\n";
        return EXIT_FAILURE;
    }
    if (H_q % H_kv != 0) {
        std::cerr << "H_q must be divisible by H_kv\n";
        return EXIT_FAILURE;
    }

    const bool is_bf16 = (dtype_str == "bf16");
    const size_t q_elems = static_cast<size_t>(B) * H_q * D;
    const size_t kv_elems = static_cast<size_t>(B) * H_kv * S_kv * D;
    const size_t po_elems = static_cast<size_t>(B) * H_q * num_splits * D;
    const size_t pml_elems = static_cast<size_t>(B) * H_q * num_splits;

    std::vector<uint16_t> h_q(q_elems);
    std::vector<uint16_t> h_k(kv_elems);
    std::vector<uint16_t> h_v(kv_elems);
    std::vector<uint16_t> h_o(q_elems, 0);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < q_elems; ++i) h_q[i] = floatToElem(dist(rng), is_bf16);
    for (size_t i = 0; i < kv_elems; ++i) h_k[i] = floatToElem(dist(rng), is_bf16);
    for (size_t i = 0; i < kv_elems; ++i) h_v[i] = floatToElem(dist(rng), is_bf16);

    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    void *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    HIP_CHECK(hipMalloc(&d_q, q_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_k, kv_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_v, kv_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_o, q_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_po, po_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pm, pml_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pl, pml_elems * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_o, 0, q_elems * sizeof(uint16_t)));

    hipModule_t module = nullptr;
    hipFunction_t split_fn = nullptr, reduce_fn = nullptr;
    HIP_CHECK(hipModuleLoad(&module, co_path.c_str()));
    HIP_CHECK(hipModuleGetFunction(&split_fn, module, split_name.c_str()));
    HIP_CHECK(hipModuleGetFunction(&reduce_fn, module, reduce_name.c_str()));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float log2e = 1.4426950408889634f;
    FdSplitArgs split_args{
        d_q, d_k, d_v, d_po, d_pm, d_pl,
        S_kv, H_q, H_kv, num_splits, scale * log2e, 0
    };
    size_t split_sz = sizeof(split_args);
    void* split_cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &split_args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &split_sz,
        HIP_LAUNCH_PARAM_END
    };

    FdReduceArgs reduce_args{
        d_po, d_pm, d_pl, d_o,
        H_q, num_splits, D, 0
    };
    size_t reduce_sz = sizeof(reduce_args);
    void* reduce_cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &reduce_args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &reduce_sz,
        HIP_LAUNCH_PARAM_END
    };

    const uint32_t split_block_x = num_waves * 64;

    double max_err = 0.0;
    size_t mismatches = 0;

    if (validate != 0) {
        HIP_CHECK(hipModuleLaunchKernel(
            split_fn, num_splits, H_q, B, split_block_x, 1, 1, 0, nullptr, nullptr, split_cfg));
        HIP_CHECK(hipModuleLaunchKernel(
            reduce_fn, 1, H_q, B, 64, 1, 1, 0, nullptr, nullptr, reduce_cfg));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_o.data(), d_o, q_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

        const uint32_t gqa_ratio = H_q / H_kv;
        const float atol = is_bf16 ? 2e-2f : 5e-3f;
        const float rtol = is_bf16 ? 2e-2f : 5e-3f;
        std::vector<float> ref_o(q_elems, 0.0f);

#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t hq = 0; hq < H_q; ++hq) {
                const uint32_t hkv = hq / gqa_ratio;
                const size_t q_base = (static_cast<size_t>(b) * H_q + hq) * D;
                const size_t kv_base = (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;

                std::vector<float> scores(S_kv);
                float max_score = -std::numeric_limits<float>::infinity();
                for (uint32_t k_idx = 0; k_idx < S_kv; ++k_idx) {
                    const size_t k_off = kv_base + static_cast<size_t>(k_idx) * D;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += elemToFloat(h_q[q_base + d], is_bf16) *
                               elemToFloat(h_k[k_off + d], is_bf16);
                    }
                    const float s = dot * scale;
                    scores[k_idx] = s;
                    if (s > max_score) max_score = s;
                }

                double sum_exp = 0.0;
                for (uint32_t k_idx = 0; k_idx < S_kv; ++k_idx) {
                    const float p = std::exp(scores[k_idx] - max_score);
                    scores[k_idx] = p;
                    sum_exp += static_cast<double>(p);
                }
                const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t k_idx = 0; k_idx < S_kv; ++k_idx) {
                        const size_t v_off = kv_base + static_cast<size_t>(k_idx) * D + d;
                        acc += static_cast<double>(scores[k_idx] * inv_sum) *
                               static_cast<double>(elemToFloat(h_v[v_off], is_bf16));
                    }
                    ref_o[q_base + d] = static_cast<float>(acc);
                }
            }
        }

        for (size_t i = 0; i < q_elems; ++i) {
            const float gpu_val = elemToFloat(h_o[i], is_bf16);
            const float ref_val = ref_o[i];
            const double err = std::abs(static_cast<double>(gpu_val) - static_cast<double>(ref_val));
            if (err > max_err) max_err = err;
            const double tol = static_cast<double>(atol) + static_cast<double>(rtol) * std::abs(static_cast<double>(ref_val));
            if (!std::isfinite(gpu_val) || err > tol) {
                ++mismatches;
            }
        }
    }

    for (int i = 0; i < warmup; ++i) {
        HIP_CHECK(hipModuleLaunchKernel(
            split_fn, num_splits, H_q, B, split_block_x, 1, 1, 0, nullptr, nullptr, split_cfg));
        HIP_CHECK(hipModuleLaunchKernel(
            reduce_fn, 1, H_q, B, 64, 1, 1, 0, nullptr, nullptr, reduce_cfg));
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start_ev = nullptr, stop_ev = nullptr;
    HIP_CHECK(hipEventCreate(&start_ev));
    HIP_CHECK(hipEventCreate(&stop_ev));
    HIP_CHECK(hipEventRecord(start_ev, nullptr));
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipModuleLaunchKernel(
            split_fn, num_splits, H_q, B, split_block_x, 1, 1, 0, nullptr, nullptr, split_cfg));
        HIP_CHECK(hipModuleLaunchKernel(
            reduce_fn, 1, H_q, B, 64, 1, 1, 0, nullptr, nullptr, reduce_cfg));
    }
    HIP_CHECK(hipEventRecord(stop_ev, nullptr));
    HIP_CHECK(hipEventSynchronize(stop_ev));

    float total_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&total_ms, start_ev, stop_ev));
    const double avg_ms = (iters > 0) ? (static_cast<double>(total_ms) / iters) : 0.0;
    const double hbm_bytes =
        static_cast<double>(B) * H_kv * S_kv * D * 2.0 * 2.0 +
        static_cast<double>(B) * H_q * D * 2.0 * 2.0;
    const double bw_gbps = (avg_ms > 0.0) ? (hbm_bytes / (avg_ms * 1e-3) / 1e9) : 0.0;

    std::cout << "B=" << B << " H_q=" << H_q << " H_kv=" << H_kv
              << " S_kv=" << S_kv << " D=" << D << " splits=" << num_splits
              << " dtype=" << dtype_str
              << " ms=" << avg_ms << " bw_gbps=" << bw_gbps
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
    HIP_CHECK(hipFree(d_po));
    HIP_CHECK(hipFree(d_pm));
    HIP_CHECK(hipFree(d_pl));

    return (validate != 0 && mismatches > 0) ? EXIT_FAILURE : EXIT_SUCCESS;
}
