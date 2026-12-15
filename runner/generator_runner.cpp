#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <limits>
#include <string>
#include <numeric>
#include <map>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/device_functions.h>
#include <hip/hip_ext.h>
#include <cmath>
#include <cstring>
#include "Utils/KernelArguments.hpp"
#include "Utils/Math.hpp"
#include "Utils/BufferUtils.hpp"
#include "Utils/toml.hpp"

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
        return *reinterpret_cast<const float *>(&u);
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

struct Bf8E5M2Fnuz {
    uint8_t bits;
    __host__ __device__ Bf8E5M2Fnuz() : bits(0) {}
    __host__ __device__ explicit Bf8E5M2Fnuz(uint8_t b) : bits(b) {}
    static inline Bf8E5M2Fnuz fromFloat(float f) {
        if (std::isnan(f)) return Bf8E5M2Fnuz(0x80);
        if (f == 0.0f) return Bf8E5M2Fnuz(0x00);
        uint8_t sign = (f < 0.0f) ? 0x80 : 0x00;
        float af = std::fabs(f);
        if (af >= 57344.0f) return Bf8E5M2Fnuz(static_cast<uint8_t>(sign | 0x7F));
        int exp_unbiased = 0;
        float m_norm = std::frexp(af, &exp_unbiased);
        int be = (exp_unbiased - 1) + 16;
        if (be >= 1) {
            float frac = 2.0f * m_norm - 1.0f;
            int mant = static_cast<int>(std::nearbyint(frac * 4.0f));
            if (mant >= 4) {
                mant = 0;
                be += 1;
            }
            if (be > 31) return Bf8E5M2Fnuz(static_cast<uint8_t>(sign | 0x7F));
            return Bf8E5M2Fnuz(static_cast<uint8_t>(sign | (be << 2) | mant));
        }
        int mant = static_cast<int>(std::nearbyint(af * 131072.0f));
        if (mant >= 4) return Bf8E5M2Fnuz(static_cast<uint8_t>(sign | (1 << 2)));
        if (mant == 0) return Bf8E5M2Fnuz(0x00);
        return Bf8E5M2Fnuz(static_cast<uint8_t>(sign | mant));
    }
    __host__ __device__ operator float() const {
        if (bits == 0x80) return std::numeric_limits<float>::quiet_NaN();
        if (bits == 0x00) return 0.0f;
        float sign = (bits & 0x80) ? -1.0f : 1.0f;
        int exp = (bits >> 2) & 0x1F;
        int mant = bits & 0x3;
        if (exp == 0) {
            return sign * static_cast<float>(mant) * (1.0f / 131072.0f);
        }
        return sign * std::ldexp(1.0f + static_cast<float>(mant) / 4.0f, exp - 16);
    }
};

struct Tf32 {
    float val;
    __host__ __device__ Tf32() : val(0.0f) {}
    __host__ __device__ explicit Tf32(float f) : val(f) {}
    static inline Tf32 fromFloat(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) return Tf32(f);
        u &= 0xFFFFE000u;
        float res = 0.0f;
        std::memcpy(&res, &u, sizeof(res));
        return Tf32(res);
    }
    __host__ __device__ operator float() const { return val; }
};

template<typename TA, typename TB, typename TC, typename TD>
void cpuGemmTyped(
    const TA *a, const TB *b, const TC *c, TD *d,
    float alpha, float beta,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    bool transA = false, bool transB = false
) {
    const uint32_t lda = transA ? k : m;
    const uint32_t ldb = transB ? n : k;
    #pragma omp parallel for collapse(2) schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(m); ++i) {
        for (std::int64_t j = 0; j < static_cast<std::int64_t>(n); ++j) {
            float acc{};

            for (std::uint32_t l = 0; l < k; ++l) {
                const float aVal = static_cast<float>(transA ? a[l + i * lda] : a[i + l * lda]);
                const float bVal = static_cast<float>(transB ? b[j + l * ldb] : b[l + j * ldb]);
                acc += aVal * bVal;
            }

            const auto dstIdx = i + j * m;
            d[dstIdx] = static_cast<TD>(beta * static_cast<float>(c[dstIdx]) + alpha * acc);
        }
    }
}

void cpuGemm(
    const float *a, const float *b, const float *c, float *d,
    float alpha, float beta,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    bool transA = false, bool transB = false
) {
    cpuGemmTyped<float, float, float, float>(a, b, c, d, alpha, beta, m, n, k, transA, transB);
}

template<size_t TileM, size_t TileN, typename TA, typename TB, typename TC, typename TD>
__global__ void naiveGemm(
    const TA *a, const TB *b, const TC *c, TD *d,
    float alpha, float beta,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    bool transA, bool transB) {
    const auto blockRow = blockIdx.x * TileM;
    const auto blockCol = blockIdx.y * TileN;
    const auto tId = threadIdx.x;
    const auto tRow = tId % TileM;
    const auto tCol = tId / TileM;
    const auto row = blockRow + tRow;
    const auto col = blockCol + tCol;
    if (row >= m || col >= n) return;

    const uint32_t lda = transA ? k : m;
    const uint32_t ldb = transB ? n : k;
    float acc{};

    for (uint32_t l = 0; l < k; ++l) {
        const float aVal = static_cast<float>(transA ? a[l + row * lda] : a[row + l * lda]);
        const float bVal = static_cast<float>(transB ? b[col + l * ldb] : b[l + col * ldb]);
        acc += aVal * bVal;
    }

    const uint64_t dstOffset = row + col * m;
    acc *= alpha;
    acc += beta * static_cast<float>(c[dstOffset]);
    d[dstOffset] = static_cast<TD>(acc);
}

template<typename TA = float, typename TB = float, typename TC = float, typename TD = float>
void launchGpuGemm(
    const TA *a, const TB *b, const TC *c, TD *d,
    float alpha, float beta,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    bool transA = false, bool transB = false) {
    constexpr size_t TileM = 16;
    constexpr size_t TileN = 16;
    const auto numWgM = (m / TileM) + !!(m % TileM);
    const auto numWgN = (n / TileN) + !!(n % TileN);
    dim3 grid(numWgM, numWgN, 1);
    dim3 block(TileM * TileN, 1, 1);
    naiveGemm<TileM, TileN><<<grid, block>>>(a, b, c, d, alpha, beta, m, n, k, transA, transB);
}

hipError_t prepareASMKernel(const std::string &funcName, const std::string &coPath, hipModule_t *module, hipFunction_t *func) {
    auto err = hipModuleLoad(module, coPath.c_str());
    err = hipModuleGetFunction(func, *module, funcName.c_str());
    return err;
}

double gflops(uint32_t m, uint32_t n, uint32_t k, float durMs) {
    return 2.0 * m * n * k / durMs * 1e-6;
}

template<typename TA = float, typename TB = float, typename TCD = float>
float memBwGiB(size_t m, size_t n, size_t k, float timeMs) {
    size_t numBytes = m * k * sizeof(TA) + n * k * sizeof(TB) + 2 * m * n * sizeof(TCD);
    return numBytes / timeMs / 1024.f / 1024.f;
}

struct AsmKernelConfig {
    std::string name;
    int aType;
    int bType;
    int cdType;
    int scalarType;
    std::tuple<int, int, int, int> mfma;
    std::tuple<int, int> waveGroup;
    std::tuple<int, int> waveTiling;
    int depthK;
    int wavefrontSize;
    int ldsUsageBytes;
    bool transA;
    bool transB;
    int wgm;
    int wgmXcc;
    int staggerU;
    std::string activation = "none";
};

inline float applyActivation(float x, const std::string &act) {
    if (act == "relu") return x > 0.0f ? x : 0.0f;
    if (act == "silu") return x / (1.0f + std::exp(-x));
    if (act == "gelu") return x / (1.0f + std::exp(-1.702f * x));
    return x;
}

AsmKernelConfig parseKernelConfigFromTable(const toml::table &tbl, const std::string &defaultName = "") {
    AsmKernelConfig config;
    if (auto nameVal = tbl["name"].value<std::string>()) {
        config.name = *nameVal;
    } else {
        config.name = defaultName;
    }
    config.aType = tbl["a_type"].value_or(0);
    config.bType = tbl["b_type"].value_or(0);
    config.cdType = tbl["cd_type"].value_or(0);
    config.scalarType = tbl["scalar_type"].value_or(0);
    config.activation = tbl["activation"].value_or(std::string("none"));

    if (auto *rawMfma = tbl["mfma"].as_array()) {
        std::get<0>(config.mfma) = rawMfma->get(0)->value_or(32);
        std::get<1>(config.mfma) = rawMfma->get(1)->value_or(32);
        std::get<2>(config.mfma) = rawMfma->get(2)->value_or(1);
        std::get<3>(config.mfma) = rawMfma->get(3)->value_or(2);
    }
    if (auto *rawWaveGroup = tbl["wave_group"].as_array()) {
        std::get<0>(config.waveGroup) = rawWaveGroup->get(0)->value_or(2);
        std::get<1>(config.waveGroup) = rawWaveGroup->get(1)->value_or(2);
    }
    if (auto *rawWaveTiling = tbl["wave_tiling"].as_array()) {
        std::get<0>(config.waveTiling) = rawWaveTiling->get(0)->value_or(2);
        std::get<1>(config.waveTiling) = rawWaveTiling->get(1)->value_or(2);
    }
    config.depthK = tbl["depth_k"].value_or(16);
    config.transA = tbl["trans_a"].value_or(false);
    config.transB = tbl["trans_b"].value_or(false);
    config.wgm = tbl["wgm"].value_or(1);
    config.wgmXcc = tbl["wgm_xcc"].value_or(1);
    config.staggerU = tbl["stagger_u"].value_or(0);
    config.wavefrontSize = tbl["wavefront_size"].value_or(64);
    config.ldsUsageBytes = tbl["lds_usage_bytes"].value_or(0);
    return config;
}

std::map<std::string, AsmKernelConfig> getAsmKernelConfigs(const std::string &path) {
    auto rawData = toml::parse_file(path);
    std::map<std::string, AsmKernelConfig> configs;
    if (auto *kernelsTable = rawData["kernels"].as_table()) {
        for (const auto &[key, node] : *kernelsTable) {
            if (auto *tbl = node.as_table()) {
                std::string kName(key.str());
                configs[kName] = parseKernelConfigFromTable(*tbl, kName);
            }
        }
    } else {
        std::string kName = "generated_gemm";
        if (auto n = rawData["name"].value<std::string>()) {
            if (!n->empty()) kName = *n;
        }
        configs[kName] = parseKernelConfigFromTable(rawData, kName);
    }
    return configs;
}

AsmKernelConfig getAsmKernelConfig(const std::string &path) {
    auto configs = getAsmKernelConfigs(path);
    if (configs.empty()) {
        throw std::runtime_error("No kernel configurations found in TOML: " + path);
    }
    return configs.begin()->second;
}

std::map<std::string, std::string> getDispatchMap(const std::string &path) {
    std::map<std::string, std::string> dispatch;
    auto rawData = toml::parse_file(path);
    if (auto *dispTable = rawData["dispatch"].as_table()) {
        for (const auto &[key, node] : *dispTable) {
            if (auto val = node.value<std::string>()) {
                dispatch[std::string(key.str())] = *val;
            }
        }
    }
    return dispatch;
}

struct AutoSelection {
    std::string kernelName;
    uint32_t splitK = 1;
    bool useStreamK = false;
    std::string source;
};

AutoSelection selectBestKernel(
    const std::map<std::string, AsmKernelConfig> &configs,
    const std::map<std::string, std::string> &dispatchMap,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    int numCUs
) {
    const std::string key = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
    auto it = dispatchMap.find(key);
    if (it != dispatchMap.end()) {
        std::string rawVal = it->second;
        std::string kName = rawVal;
        uint32_t dispSplitK = 1;
        bool dispStreamK = false;
        auto barPos = rawVal.find('|');
        if (barPos != std::string::npos) {
            kName = rawVal.substr(0, barPos);
            std::string mode = rawVal.substr(barPos + 1);
            if (mode == "sk") {
                dispStreamK = true;
            } else if (mode.rfind("gsu=", 0) == 0) {
                try {
                    int g = std::stoi(mode.substr(4));
                    if (g >= 1) dispSplitK = static_cast<uint32_t>(g);
                } catch (...) {}
            }
        }
        if (configs.count(kName)) {
            return {kName, dispSplitK, dispStreamK, "dispatch"};
        }
    }

    AutoSelection best{configs.begin()->first, 1, false, "heuristic"};
    double bestScore = -1.0;
    const uint64_t cus = static_cast<uint64_t>(std::max(1, numCUs));
    for (const auto &[name, cfg] : configs) {
        const uint64_t bm = static_cast<uint64_t>(std::get<0>(cfg.mfma)) * std::get<0>(cfg.waveGroup) * std::get<0>(cfg.waveTiling);
        const uint64_t bn = static_cast<uint64_t>(std::get<1>(cfg.mfma)) * std::get<1>(cfg.waveGroup) * std::get<1>(cfg.waveTiling);
        const uint64_t depthK = std::max<uint64_t>(1, cfg.depthK);
        const uint64_t gridM = (m + bm - 1) / bm;
        const uint64_t gridN = (n + bn - 1) / bn;
        const uint64_t grid = gridM * gridN;
        const uint64_t kTiles = (k + depthK - 1) / depthK;
        const double tileEff = static_cast<double>(static_cast<uint64_t>(m) * n) / static_cast<double>(gridM * bm * gridN * bn);
        const double ai = static_cast<double>(bm * bn) / static_cast<double>(bm + bn);
        const double aiFactor = 0.85 + 0.15 * std::min(ai / 120.0, 1.0);
        const double kAlign = ((k % depthK) == 0) ? 1.02 : 1.0;

        // Mode 1: DP (splitK=1, streamK=false)
        const uint64_t waves = (grid + cus - 1) / cus;
        const double cuEffDp = static_cast<double>(grid) / static_cast<double>(waves * cus);
        const bool preferXcc = (waves > 1);
        const double xccTie = ((cfg.wgmXcc > 1) == preferXcc) ? 1e-4 : 0.0;
        const double scoreDp = cuEffDp * tileEff * aiFactor * kAlign + xccTie;
        if (scoreDp > bestScore) {
            bestScore = scoreDp;
            best = {name, 1, false, "heuristic"};
        }

        // Mode 2: Stream-K (for wave-quantized grids > cus)
        if (grid > cus && (grid % cus) != 0 && kTiles >= 4) {
            const double scoreSk = 0.88 * tileEff * aiFactor * kAlign;
            if (scoreSk > bestScore) {
                bestScore = scoreSk;
                best = {name, 1, true, "heuristic"};
            }
        }

        // Mode 3: Split-K (for small-grid deep-K problems)
        if (grid < cus) {
            for (uint32_t s : {2u, 4u, 8u}) {
                if (kTiles < 4 * s) continue;
                const uint64_t effGrid = grid * s;
                const uint64_t wavesS = (effGrid + cus - 1) / cus;
                const double cuEffS = static_cast<double>(effGrid) / static_cast<double>(wavesS * cus);
                const double wsPenalty = 1.0 / (1.0 + 0.08 * s * static_cast<double>(static_cast<uint64_t>(m) * n) / std::max(1.0, static_cast<double>(k) * (m + n)));
                const double scoreSplitK = cuEffS * tileEff * aiFactor * kAlign * wsPenalty * 0.94;
                if (scoreSplitK > bestScore) {
                    bestScore = scoreSplitK;
                    best = {name, s, false, "heuristic"};
                }
            }
        }
    }
    return best;
}

inline int parseActType(const std::string &act) {
    if (act == "relu") return 1;
    if (act == "silu") return 2;
    if (act == "gelu") return 3;
    return 0;
}

__global__ void splitk_reduce_kernel(
    const void *workspace,
    const void *c,
    void *d,
    uint32_t totalElems,
    uint32_t splitK,
    float alpha,
    float beta,
    uint32_t cdType,
    int actType
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalElems) return;

    if (cdType == 7) {
        const int32_t *ws = static_cast<const int32_t *>(workspace);
        int64_t sum = 0;
        for (uint32_t s = 0; s < splitK; ++s) {
            sum += ws[static_cast<size_t>(s) * totalElems + idx];
        }
        int64_t res = static_cast<int64_t>(alpha) * sum;
        if (beta != 0.0f) {
            res += static_cast<int64_t>(beta) * static_cast<const int32_t *>(c)[idx];
        }
        static_cast<int32_t *>(d)[idx] = static_cast<int32_t>(res);
        return;
    }

    const float *ws = static_cast<const float *>(workspace);
    float sum = 0.0f;
    for (uint32_t s = 0; s < splitK; ++s) {
        sum += ws[static_cast<size_t>(s) * totalElems + idx];
    }
    float res = alpha * sum;
    if (beta != 0.0f) {
        float cVal = 0.0f;
        if (cdType == 1) {
            cVal = __half2float(static_cast<const __half *>(c)[idx]);
        } else if (cdType == 2) {
            uint32_t u = static_cast<uint32_t>(static_cast<const uint16_t *>(c)[idx]) << 16;
            cVal = __uint_as_float(u);
        } else {
            cVal = static_cast<const float *>(c)[idx];
        }
        res += beta * cVal;
    }
    if (actType == 1) {
        res = res > 0.0f ? res : 0.0f;
    } else if (actType == 2) {
        res = res / (1.0f + expf(-res));
    } else if (actType == 3) {
        res = res / (1.0f + expf(-1.702f * res));
    }
    if (cdType == 1) {
        static_cast<__half *>(d)[idx] = __float2half(res);
    } else if (cdType == 2) {
        uint32_t u = __float_as_uint(res);
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7fffu + lsb;
        static_cast<uint16_t *>(d)[idx] = static_cast<uint16_t>(u >> 16);
    } else {
        static_cast<float *>(d)[idx] = res;
    }
}

using AsmLaunchArgs = std::tuple<KernelArguments, int, int, int, int, int, int, int, int, int, uint32_t, uint32_t>;
AsmLaunchArgs makeKernelArguments(const AsmKernelConfig &config, const void *a, const void *b, const void *c, void *d, float alpha, float beta, uint32_t m, uint32_t n, uint32_t k, uint32_t splitK = 1, void *skWorkspace = nullptr, void *skFlags = nullptr, uint32_t skTiles = 0, uint32_t skWgs = 0) {
    const auto mt0 = std::get<0>(config.mfma) * std::get<0>(config.waveGroup) * std::get<0>(config.waveTiling);
    const auto mt1 = std::get<1>(config.mfma) * std::get<1>(config.waveGroup) * std::get<1>(config.waveTiling);
    const auto numWorkgroups0 = m / mt0 + !!(m % mt0);
    const auto numWorkgroups1 = n / mt1 + !!(n % mt1);
    const auto lda = config.transA ? k : m;
    const auto ldb = config.transB ? n : k;
    const auto ldc = m;
    const auto ldd = m;
    KernelArguments kArgs;
    kArgs.append(a);
    kArgs.append(b);
    kArgs.append(c);
    kArgs.append(d);
    kArgs.append(m);
    kArgs.append(n);
    kArgs.append(k);
    kArgs.append(lda);
    kArgs.append(ldb);
    kArgs.append(ldc);
    kArgs.append(ldd);
    kArgs.append(alpha);
    kArgs.append(beta);
    kArgs.append<int32_t>(numWorkgroups0);
    kArgs.append<int32_t>(numWorkgroups1);
    kArgs.append<int32_t>(splitK);
    kArgs.append(skWorkspace);
    kArgs.append(skFlags);
    kArgs.append<int32_t>(skTiles);
    kArgs.append<int32_t>(skWgs);
    kArgs.applyAlignment();
    const auto ldsUsageBytes = config.ldsUsageBytes;
    const auto numWaves = std::get<0>(config.waveGroup) * std::get<1>(config.waveGroup);
    const auto numWorkitems = numWaves * config.wavefrontSize;
    return {kArgs, mt0, mt1, config.depthK, numWorkgroups0, numWorkgroups1, ldsUsageBytes, numWaves, numWorkitems, config.wgmXcc, splitK, skWgs};
}

hipError_t launchASMKernel(hipFunction_t func, AsmLaunchArgs &launchArgs) {
    const auto ldsUsageBytes = std::get<6>(launchArgs);
    const auto numWaves = std::get<7>(launchArgs);
    const auto numWorkitems = std::get<8>(launchArgs);
    const auto numWorkgroups0 = std::get<4>(launchArgs);
    const auto numWorkgroups1 = std::get<5>(launchArgs);
    const auto wgmXcc = std::get<9>(launchArgs);
    const auto splitK = std::get<10>(launchArgs);
    const auto skWgs = std::get<11>(launchArgs);
    auto &kArgs = std::get<0>(launchArgs);
    std::size_t argSize = kArgs.size();
    void *args[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER,
        kArgs.buffer(),
        HIP_LAUNCH_PARAM_BUFFER_SIZE,
        &argSize,
        HIP_LAUNCH_PARAM_END
    };
    const auto gridDim0 = (skWgs > 0) ? (skWgs * numWorkitems)
                                      : ((wgmXcc > 1) ? (numWorkgroups0 * numWorkgroups1 * numWorkitems) : (numWorkgroups0 * numWorkitems));
    const auto gridDim1 = (skWgs > 0 || wgmXcc > 1) ? 1 : numWorkgroups1;
    const auto gridDim2 = (skWgs > 0) ? 1u : splitK;
    return hipExtModuleLaunchKernel(func, gridDim0, gridDim1, gridDim2, numWorkitems, 1, 1, 0, nullptr, nullptr, args);
}

hipError_t launchASMKernel(hipFunction_t func, AsmKernelConfig &config, const void *a, const void *b, const void *c, void *d, float alpha, float beta, uint32_t m, uint32_t n, uint32_t k, uint32_t splitK = 1, void *skWorkspace = nullptr, void *skFlags = nullptr, uint32_t skTiles = 0, uint32_t skWgs = 0) {
    auto launchArgs = makeKernelArguments(config, a, b, c, d, alpha, beta, m, n, k, splitK, skWorkspace, skFlags, skTiles, skWgs);
    return launchASMKernel(func, launchArgs);
}

std::pair<uint32_t, uint32_t> computeStreamKParams(const AsmKernelConfig &cfg, uint32_t m, uint32_t n, uint32_t k, uint32_t numCUs, bool streamK) {
    if (!streamK) return {0, 0};
    const uint32_t mt0 = std::get<0>(cfg.mfma) * std::get<0>(cfg.waveGroup) * std::get<0>(cfg.waveTiling);
    const uint32_t mt1 = std::get<1>(cfg.mfma) * std::get<1>(cfg.waveGroup) * std::get<1>(cfg.waveTiling);
    const uint32_t totalTiles = (m / mt0 + !!(m % mt0)) * (n / mt1 + !!(n % mt1));
    const uint32_t kTiles = (k + cfg.depthK - 1) / cfg.depthK;
    if (kTiles == 0) return {0, 0};
    if (totalTiles < numCUs) {
        uint32_t maxSkWgs = std::min<uint32_t>(numCUs, totalTiles * std::min<uint32_t>(kTiles, 8u));
        return {totalTiles, maxSkWgs};
    }
    const uint32_t rem = totalTiles % numCUs;
    if (rem == 0) return {0, 0};
    return {numCUs + rem, numCUs};
}

int main(int argc, char **argv) {
    if (argc <= 8) {
        std::cerr << "Usage: " << argv[0] << " <coPath> <tomlPath> <m> <n> <k> <warmupRuns> <numRuns> <validation> [kernel_name|--all|--auto] [beta] [--init-const]\n";
        return -1;
    }

    bool initConst = false;
    bool streamK = false;
    bool userStreamK = false;
    float alpha{1.f};
    uint32_t splitK = 1;
    bool userSplitK = false;
    for (int i = 10; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--init-const") {
            initConst = true;
        } else if (arg == "--stream-k") {
            streamK = true;
            userStreamK = true;
        } else if (arg == "--alpha" && i + 1 < argc) {
            alpha = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--split-k" && i + 1 < argc) {
            splitK = std::max<uint32_t>(1, static_cast<uint32_t>(std::atoi(argv[++i])));
            userSplitK = true;
        }
    }

    auto allConfigs = getAsmKernelConfigs(argv[2]);
    std::string targetKernel = (argc > 9) ? argv[9] : "";
    if (targetKernel.empty()) {
        if (allConfigs.size() > 1) {
            targetKernel = "--all";
        } else if (!allConfigs.empty()) {
            targetKernel = allConfigs.begin()->first;
        }
    }

    hipError_t err{};
    hipModule_t mod;
    err = hipModuleLoad(&mod, argv[1]);
    if (err != hipSuccess) {
        std::cerr << "Failed to load module: " << argv[1] << '\n';
        return -1;
    }

    const uint32_t m = std::atoi(argv[3]);
    const uint32_t n = std::atoi(argv[4]);
    const uint32_t k = std::atoi(argv[5]);

    if (targetKernel == "--auto") {
        auto dispatchMap = getDispatchMap(argv[2]);
        int numCUs = 304;
        (void)hipDeviceGetAttribute(&numCUs, hipDeviceAttributeMultiprocessorCount, 0);
        auto sel = selectBestKernel(allConfigs, dispatchMap, m, n, k, numCUs);
        targetKernel = sel.kernelName;
        if (!userSplitK && !userStreamK) {
            splitK = sel.splitK;
            streamK = sel.useStreamK;
        }
        std::string modeStr = streamK ? "StreamK" : (splitK > 1 ? ("SplitK(" + std::to_string(splitK) + ")") : "DP");
        std::cout << "[AUTO_SELECT] M=" << m << " N=" << n << " K=" << k
                  << " -> " << targetKernel << " (mode=" << modeStr
                  << ", source=" << sel.source << ", CUs=" << numCUs << ")\n";
    }
    std::vector<float> cpuA(m * k, 1);
    std::vector<float> cpuB(k * n, 1);
    std::vector<float> cpuC(m * n, 0);
    std::vector<float> cpuD(m * n, 1);
    randomize(begin(cpuA), end(cpuA));
    randomize(begin(cpuB), end(cpuB));
    randomize(begin(cpuC), end(cpuC));
    float beta = (argc > 10 && std::string(argv[10]) != "--init-const" && std::string(argv[10]) != "--alpha" && std::string(argv[10]) != "--split-k" && std::string(argv[10]) != "--stream-k")
                     ? static_cast<float>(std::atof(argv[10]))
                     : 0.0f;
    std::cout << "[INFO] Running with alpha=" << alpha << ", beta=" << beta << ", splitK=" << splitK << ", streamK=" << (streamK ? 1 : 0) << '\n';
    const uint32_t numRuns = std::atoi(argv[7]);
    const uint32_t numWarmupRuns = std::atoi(argv[6]);
    const bool validation = (std::atoi(argv[8]) != 0);
    if (initConst && !validation) {
        std::cout << "[INFO] Input init: const 0x3c (matching hipBLASLt benchmark)\n";
    }

    bool hasFp16 = false;
    bool hasBf16 = false;
    bool hasFp8 = false;
    bool hasBf8 = false;
    bool hasTf32 = false;
    bool hasInt8 = false;
    bool hasCdFp16 = false;
    bool hasCdBf16 = false;
    bool hasCdInt32 = false;
    for (const auto &[kName, cfg] : allConfigs) {
        if (cfg.aType == 1 || cfg.bType == 1) hasFp16 = true;
        if (cfg.aType == 2 || cfg.bType == 2) hasBf16 = true;
        if (cfg.aType == 3 || cfg.bType == 3) hasInt8 = true;
        if (cfg.aType == 4 || cfg.bType == 4) hasFp8 = true;
        if (cfg.aType == 5 || cfg.bType == 5) hasBf8 = true;
        if (cfg.aType == 6 || cfg.bType == 6) hasTf32 = true;
        if (cfg.cdType == 1) hasCdFp16 = true;
        if (cfg.cdType == 2) hasCdBf16 = true;
        if (cfg.cdType == 7) hasCdInt32 = true;
    }

    std::vector<__half> cpuA_half;
    std::vector<__half> cpuB_half;
    if (hasFp16) {
        cpuA_half.resize(m * k);
        cpuB_half.resize(k * n);
        for (size_t i = 0; i < m * k; ++i) {
            cpuA_half[i] = __float2half(cpuA[i]);
        }
        for (size_t i = 0; i < k * n; ++i) {
            cpuB_half[i] = __float2half(cpuB[i]);
        }
    }
    std::vector<Bf16> cpuA_bf16;
    std::vector<Bf16> cpuB_bf16;
    if (hasBf16) {
        cpuA_bf16.resize(m * k);
        cpuB_bf16.resize(k * n);
        for (size_t i = 0; i < m * k; ++i) {
            cpuA_bf16[i] = Bf16::fromFloat(cpuA[i]);
        }
        for (size_t i = 0; i < k * n; ++i) {
            cpuB_bf16[i] = Bf16::fromFloat(cpuB[i]);
        }
    }
    std::vector<Fp8E4M3Fnuz> cpuA_fp8;
    std::vector<Fp8E4M3Fnuz> cpuB_fp8;
    if (hasFp8) {
        cpuA_fp8.resize(m * k);
        cpuB_fp8.resize(k * n);
        for (size_t i = 0; i < m * k; ++i) {
            cpuA_fp8[i] = Fp8E4M3Fnuz::fromFloat(cpuA[i]);
        }
        for (size_t i = 0; i < k * n; ++i) {
            cpuB_fp8[i] = Fp8E4M3Fnuz::fromFloat(cpuB[i]);
        }
    }
    std::vector<Bf8E5M2Fnuz> cpuA_bf8;
    std::vector<Bf8E5M2Fnuz> cpuB_bf8;
    if (hasBf8) {
        cpuA_bf8.resize(m * k);
        cpuB_bf8.resize(k * n);
        for (size_t i = 0; i < m * k; ++i) {
            cpuA_bf8[i] = Bf8E5M2Fnuz::fromFloat(cpuA[i]);
        }
        for (size_t i = 0; i < k * n; ++i) {
            cpuB_bf8[i] = Bf8E5M2Fnuz::fromFloat(cpuB[i]);
        }
    }
    std::vector<Tf32> cpuA_tf32;
    std::vector<Tf32> cpuB_tf32;
    if (hasTf32) {
        cpuA_tf32.resize(m * k);
        cpuB_tf32.resize(k * n);
        for (size_t i = 0; i < m * k; ++i) {
            cpuA_tf32[i] = Tf32::fromFloat(cpuA[i]);
        }
        for (size_t i = 0; i < k * n; ++i) {
            cpuB_tf32[i] = Tf32::fromFloat(cpuB[i]);
        }
    }
    std::vector<__half> cpuC_half;
    if (hasCdFp16) {
        cpuC_half.resize(m * n);
        for (size_t i = 0; i < m * n; ++i) cpuC_half[i] = __float2half(cpuC[i]);
    }
    std::vector<Bf16> cpuC_bf16;
    if (hasCdBf16) {
        cpuC_bf16.resize(m * n);
        for (size_t i = 0; i < m * n; ++i) cpuC_bf16[i] = Bf16::fromFloat(cpuC[i]);
    }
    std::vector<int8_t> cpuA_i8;
    std::vector<int8_t> cpuB_i8;
    if (hasInt8) {
        cpuA_i8.resize(m * k);
        cpuB_i8.resize(k * n);
        for (size_t i = 0; i < m * k; ++i) {
            cpuA_i8[i] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(cpuA[i] * 16.0f)), -127, 127));
        }
        for (size_t i = 0; i < k * n; ++i) {
            cpuB_i8[i] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(cpuB[i] * 16.0f)), -127, 127));
        }
    }
    std::vector<int32_t> cpuC_i32;
    if (hasCdInt32) {
        cpuC_i32.resize(m * n);
        for (size_t i = 0; i < m * n; ++i) cpuC_i32[i] = static_cast<int32_t>(std::nearbyint(cpuC[i]));
    }

    void *gpuA{};
    void *gpuB{};
    float *gpuC{};
    float *gpuD{};
    size_t max_mt0 = 512, max_mt1 = 256;
    for (const auto &[kName, cfg] : allConfigs) {
        max_mt0 = std::max(max_mt0, (size_t)(std::get<0>(cfg.mfma) * std::get<0>(cfg.waveGroup) * std::get<0>(cfg.waveTiling)));
        max_mt1 = std::max(max_mt1, (size_t)(std::get<1>(cfg.mfma) * std::get<1>(cfg.waveGroup) * std::get<1>(cfg.waveTiling)));
    }
    size_t padded_m = ((m + max_mt0 - 1) / max_mt0) * max_mt0;
    size_t padded_n = ((n + max_mt1 - 1) / max_mt1) * max_mt1;
    size_t padded_k = ((k + 63) / 64) * 64;
    size_t allocBytesA = padded_m * padded_k * sizeof(float);
    size_t allocBytesB = padded_n * padded_k * sizeof(float);
    size_t allocBytesC = padded_m * padded_n * sizeof(float);
    size_t allocBytesD = padded_m * padded_n * sizeof(float);

    err = hipMalloc(&gpuA, allocBytesA);
    err = hipMalloc(&gpuB, allocBytesB);
    err = hipMalloc(&gpuC, allocBytesC);
    err = hipMalloc(&gpuD, allocBytesD);
    (void)hipMemset(gpuA, 0, allocBytesA);
    (void)hipMemset(gpuB, 0, allocBytesB);
    (void)hipMemset(gpuC, 0, allocBytesC);
    (void)hipMemset(gpuD, 0, allocBytesD);
    auto uploadMatrix = [&](void *dst, int dtype, size_t elems, bool isA) {
        if (dtype == 1) {
            const auto &vec = isA ? cpuA_half : cpuB_half;
            (void)hipMemcpyHtoD(dst, vec.data(), elems * sizeof(__half));
        } else if (dtype == 2) {
            const auto &vec = isA ? cpuA_bf16 : cpuB_bf16;
            (void)hipMemcpyHtoD(dst, vec.data(), elems * sizeof(Bf16));
        } else if (dtype == 3) {
            const auto &vec = isA ? cpuA_i8 : cpuB_i8;
            (void)hipMemcpyHtoD(dst, vec.data(), elems * sizeof(int8_t));
        } else if (dtype == 4) {
            const auto &vec = isA ? cpuA_fp8 : cpuB_fp8;
            (void)hipMemcpyHtoD(dst, vec.data(), elems * sizeof(Fp8E4M3Fnuz));
        } else if (dtype == 5) {
            const auto &vec = isA ? cpuA_bf8 : cpuB_bf8;
            (void)hipMemcpyHtoD(dst, vec.data(), elems * sizeof(Bf8E5M2Fnuz));
        } else if (dtype == 6) {
            const auto &vec = isA ? cpuA : cpuB;
            (void)hipMemcpyHtoD(dst, vec.data(), elems * sizeof(float));
        } else {
            const auto &vec = isA ? cpuA : cpuB;
            (void)hipMemcpyHtoD(dst, vec.data(), elems * sizeof(float));
        }
    };
    auto uploadC = [&](int cdType) {
        if (cdType == 1) {
            (void)hipMemcpyHtoD(gpuC, cpuC_half.data(), m * n * sizeof(__half));
        } else if (cdType == 2) {
            (void)hipMemcpyHtoD(gpuC, cpuC_bf16.data(), m * n * sizeof(Bf16));
        } else if (cdType == 7) {
            (void)hipMemcpyHtoD(gpuC, cpuC_i32.data(), m * n * sizeof(int32_t));
        } else {
            (void)hipMemcpyHtoD(gpuC, cpuC.data(), m * n * sizeof(float));
        }
    };
    auto downloadD = [&](int cdType, std::vector<float> &out) {
        out.resize(m * n);
        if (cdType == 1) {
            std::vector<__half> tmp(m * n);
            (void)hipMemcpyDtoH(tmp.data(), gpuD, m * n * sizeof(__half));
            for (size_t i = 0; i < m * n; ++i) out[i] = __half2float(tmp[i]);
        } else if (cdType == 2) {
            std::vector<Bf16> tmp(m * n);
            (void)hipMemcpyDtoH(tmp.data(), gpuD, m * n * sizeof(Bf16));
            for (size_t i = 0; i < m * n; ++i) out[i] = static_cast<float>(tmp[i]);
        } else if (cdType == 7) {
            std::vector<int32_t> tmp(m * n);
            (void)hipMemcpyDtoH(tmp.data(), gpuD, m * n * sizeof(int32_t));
            for (size_t i = 0; i < m * n; ++i) out[i] = static_cast<float>(tmp[i]);
        } else {
            (void)hipMemcpyDtoH(out.data(), gpuD, m * n * sizeof(float));
        }
    };
    auto runCpuGemm = [&](int aType, int bType, int cdType, bool transA, bool transB) {
        if (aType == 3 && bType == 3) {
            const uint32_t lda = transA ? k : m;
            const uint32_t ldb = transB ? n : k;
            #pragma omp parallel for collapse(2) schedule(static)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(m); ++i) {
                for (std::int64_t j = 0; j < static_cast<std::int64_t>(n); ++j) {
                    int32_t acc = 0;
                    for (std::uint32_t l = 0; l < k; ++l) {
                        int32_t av = transA ? cpuA_i8[l + i * lda] : cpuA_i8[i + l * lda];
                        int32_t bv = transB ? cpuB_i8[j + l * ldb] : cpuB_i8[l + j * ldb];
                        acc += av * bv;
                    }
                    const auto dstIdx = i + j * m;
                    if (cdType == 7) {
                        int32_t cval = (beta != 0.0f) ? cpuC_i32[dstIdx] : 0;
                        cpuD[dstIdx] = static_cast<float>(acc + cval);
                    } else {
                        float cval = (cdType == 1) ? __half2float(cpuC_half[dstIdx])
                                                   : ((cdType == 2) ? static_cast<float>(cpuC_bf16[dstIdx]) : cpuC[dstIdx]);
                        cpuD[dstIdx] = beta * cval + alpha * static_cast<float>(acc);
                    }
                }
            }
            return;
        }
        auto dispatchC = [&](const auto *pA, const auto *pB) {
            if (cdType == 1) {
                cpuGemmTyped(pA, pB, cpuC_half.data(), cpuD.data(), alpha, beta, m, n, k, transA, transB);
            } else if (cdType == 2) {
                cpuGemmTyped(pA, pB, cpuC_bf16.data(), cpuD.data(), alpha, beta, m, n, k, transA, transB);
            } else {
                cpuGemmTyped(pA, pB, cpuC.data(), cpuD.data(), alpha, beta, m, n, k, transA, transB);
            }
        };
        if (aType == 1 && bType == 1) dispatchC(cpuA_half.data(), cpuB_half.data());
        else if (aType == 2 && bType == 2) dispatchC(cpuA_bf16.data(), cpuB_bf16.data());
        else if (aType == 4 && bType == 4) dispatchC(cpuA_fp8.data(), cpuB_fp8.data());
        else if (aType == 5 && bType == 5) dispatchC(cpuA_bf8.data(), cpuB_bf8.data());
        else if (aType == 4 && bType == 5) dispatchC(cpuA_fp8.data(), cpuB_bf8.data());
        else if (aType == 5 && bType == 4) dispatchC(cpuA_bf8.data(), cpuB_fp8.data());
        else if (aType == 6 && bType == 6) dispatchC(cpuA_tf32.data(), cpuB_tf32.data());
        else dispatchC(cpuA.data(), cpuB.data());
    };
    auto quantizeRefD = [&](int cdType) {
        if (cdType == 1) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < cpuD.size(); ++i) cpuD[i] = __half2float(__float2half(cpuD[i]));
        } else if (cdType == 2) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < cpuD.size(); ++i) cpuD[i] = static_cast<float>(Bf16::fromFloat(cpuD[i]));
        }
    };
    if (initConst && !validation) {
        int fillByte = hasBf16 ? 0x3f : 0x3c;
        (void)hipMemset(gpuA, fillByte, allocBytesA);
        (void)hipMemset(gpuB, fillByte, allocBytesB);
    } else if (!allConfigs.empty()) {
        const auto &firstCfg = allConfigs.begin()->second;
        uploadMatrix(gpuA, firstCfg.aType, m * k, true);
        uploadMatrix(gpuB, firstCfg.bType, n * k, false);
        uploadC(firstCfg.cdType);
    } else {
        uploadMatrix(gpuA, 0, m * k, true);
        uploadMatrix(gpuB, 0, n * k, false);
        uploadC(0);
    }
    if (allConfigs.empty()) {
        err = hipMemcpyHtoD(gpuC, cpuC.data(), m * n * sizeof(float));
    }
    hipEvent_t start, stop;
    err = hipEventCreate(&start);
    err = hipEventCreate(&stop);
    float dur{};

    // Warmup & benchmark for HIP naive kernel
    uint32_t naiveWarmups = (targetKernel == "--all" || !validation || hasCdFp16 || hasCdBf16 || hasInt8 || hasCdInt32) ? 0 : numWarmupRuns;
    uint32_t naiveRuns = (targetKernel == "--all" || !validation || hasCdFp16 || hasCdBf16 || hasInt8 || hasCdInt32) ? 0 : numRuns;
    if (naiveRuns > 0) {
        for (uint32_t i = 0; i < naiveWarmups; ++i) {
            if (hasFp16) {
                launchGpuGemm(static_cast<const __half*>(gpuA), static_cast<const __half*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            } else if (hasBf16) {
                launchGpuGemm(static_cast<const Bf16*>(gpuA), static_cast<const Bf16*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            } else if (hasFp8) {
                launchGpuGemm(static_cast<const Fp8E4M3Fnuz*>(gpuA), static_cast<const Fp8E4M3Fnuz*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            } else {
                launchGpuGemm(static_cast<const float*>(gpuA), static_cast<const float*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            }
        }
        err = hipDeviceSynchronize();
        err = hipEventRecord(start);
        for (uint32_t i = 0; i < naiveRuns; ++i) {
            if (hasFp16) {
                launchGpuGemm(static_cast<const __half*>(gpuA), static_cast<const __half*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            } else if (hasBf16) {
                launchGpuGemm(static_cast<const Bf16*>(gpuA), static_cast<const Bf16*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            } else if (hasFp8) {
                launchGpuGemm(static_cast<const Fp8E4M3Fnuz*>(gpuA), static_cast<const Fp8E4M3Fnuz*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            } else {
                launchGpuGemm(static_cast<const float*>(gpuA), static_cast<const float*>(gpuB), gpuC, gpuD, alpha, beta, m, n, k);
            }
        }
        err = hipEventRecord(stop);
        err = hipDeviceSynchronize();
        err = hipEventElapsedTime(&dur, start, stop);
        float naiveBw = hasFp16 ? memBwGiB<__half, __half, float>(m, n, k, dur / naiveRuns)
                                : (hasBf16 ? memBwGiB<Bf16, Bf16, float>(m, n, k, dur / naiveRuns)
                                           : (hasFp8 ? memBwGiB<Fp8E4M3Fnuz, Fp8E4M3Fnuz, float>(m, n, k, dur / naiveRuns)
                                                     : memBwGiB<float, float, float>(m, n, k, dur / naiveRuns)));
        std::cout << "HIP gemm: " << dur / naiveRuns << " ms\n"
                  << "Gflops: " << gflops(m, n, k, dur / naiveRuns) << '\n'
                  << "GiB/s: " << naiveBw << '\n';
    }

    size_t numMismatches{};
    int numCUsInt = 304;
    (void)hipDeviceGetAttribute(&numCUsInt, hipDeviceAttributeMultiprocessorCount, 0);
    const uint32_t numCUs = static_cast<uint32_t>(std::max(1, numCUsInt));

    void *gpuWorkspace = nullptr;
    if (!streamK && splitK > 1) {
        err = hipMalloc(&gpuWorkspace, static_cast<size_t>(splitK) * m * n * sizeof(float));
        if (err != hipSuccess) {
            std::cerr << "Failed to allocate Split-K workspace\n";
            return -1;
        }
    }
    void *gpuSkWorkspace = nullptr;
    void *gpuSkFlags = nullptr;
    if (streamK) {
        size_t maxTileBytes = 256ULL * 256ULL * sizeof(float);
        for (const auto &[kName, cfg] : allConfigs) {
            size_t mt0 = std::get<0>(cfg.mfma) * std::get<0>(cfg.waveGroup) * std::get<0>(cfg.waveTiling);
            size_t mt1 = std::get<1>(cfg.mfma) * std::get<1>(cfg.waveGroup) * std::get<1>(cfg.waveTiling);
            maxTileBytes = std::max(maxTileBytes, mt0 * mt1 * sizeof(float));
        }
        err = hipMalloc(&gpuSkWorkspace, static_cast<size_t>(numCUs) * maxTileBytes);
        if (err != hipSuccess) {
            std::cerr << "Failed to allocate Stream-K workspace\n";
            return -1;
        }
        err = hipMalloc(&gpuSkFlags, static_cast<size_t>(numCUs) * sizeof(uint32_t));
        if (err != hipSuccess) {
            std::cerr << "Failed to allocate Stream-K flags\n";
            return -1;
        }
        err = hipMemset(gpuSkFlags, 0, static_cast<size_t>(numCUs) * sizeof(uint32_t));
    }
    const uint32_t totalElems = m * n;
    const uint32_t reduceBlocks = (totalElems + 255) / 256;

    if (targetKernel == "--all") {
        std::string bestKernel;
        float minDur = std::numeric_limits<float>::max();
        double maxGflops = 0.0;
        bool cpuD_computed = false;
        bool cachedTransA = false;
        bool cachedTransB = false;
        uint32_t cachedAType = 0;
        uint32_t cachedBType = 0;
        uint32_t cachedCdType = 0;
        std::string cachedActivation = "";

        for (auto &[kName, cfg] : allConfigs) {
            hipFunction_t func;
            err = hipModuleGetFunction(&func, mod, kName.c_str());
            if (err != hipSuccess) {
                err = hipModuleGetFunction(&func, mod, "generated_gemm");
                if (err != hipSuccess) {
                    std::cerr << "Failed to get function for: " << kName << '\n';
                    continue;
                }
            }

            (void)hipMemset(gpuD, 0, allocBytesD);
            if (initConst && !validation) {
                (void)hipMemset(gpuA, (cfg.aType == 2 || cfg.aType == 6) ? 0x3f : 0x3c, allocBytesA);
                (void)hipMemset(gpuB, (cfg.bType == 2 || cfg.bType == 6) ? 0x3f : 0x3c, allocBytesB);
            } else {
                uploadMatrix(gpuA, cfg.aType, m * k, true);
                uploadMatrix(gpuB, cfg.bType, n * k, false);
                if (beta != 0.0f) uploadC(cfg.cdType);
            }
            auto [skTiles, skWgs] = computeStreamKParams(cfg, m, n, k, numCUs, streamK);
            const uint32_t kTiles = (k + cfg.depthK - 1) / cfg.depthK;
            const uint32_t effSplitK = (skWgs > 0) ? 1u : std::max<uint32_t>(1, std::min<uint32_t>(splitK, kTiles));
            void *pass1Out = (effSplitK > 1) ? gpuWorkspace : gpuD;
            auto asmKernArgs = makeKernelArguments(cfg, gpuA, gpuB, gpuC, pass1Out, alpha, beta, m, n, k, effSplitK, gpuSkWorkspace, gpuSkFlags, skTiles, skWgs);
            int actType = parseActType(cfg.activation);
            for (uint32_t i = 0; i < numWarmupRuns; ++i) {
                (void)launchASMKernel(func, asmKernArgs);
                if (effSplitK > 1) {
                    hipLaunchKernelGGL(splitk_reduce_kernel, dim3(reduceBlocks), dim3(256), 0, nullptr, gpuWorkspace, gpuC, gpuD, totalElems, effSplitK, alpha, beta, cfg.cdType, actType);
                }
            }
            err = hipDeviceSynchronize();

            err = hipEventRecord(start);
            for (uint32_t i = 0; i < numRuns; ++i) {
                (void)launchASMKernel(func, asmKernArgs);
                if (effSplitK > 1) {
                    hipLaunchKernelGGL(splitk_reduce_kernel, dim3(reduceBlocks), dim3(256), 0, nullptr, gpuWorkspace, gpuC, gpuD, totalElems, effSplitK, alpha, beta, cfg.cdType, actType);
                }
            }
            err = hipEventRecord(stop);
            err = hipDeviceSynchronize();

            float kernelDur{};
            err = hipEventElapsedTime(&kernelDur, start, stop);
            float avgMs = kernelDur / numRuns;
            double gf = gflops(m, n, k, avgMs);
            std::cout << "[BATCH_BENCH] " << kName << " | " << avgMs << " ms | " << gf << " Gflops\n";

            if (validation) {
                if (!cpuD_computed || cachedTransA != cfg.transA || cachedTransB != cfg.transB || cachedAType != cfg.aType || cachedBType != cfg.bType || cachedCdType != static_cast<uint32_t>(cfg.cdType) || cachedActivation != cfg.activation) {
                    runCpuGemm(cfg.aType, cfg.bType, cfg.cdType, cfg.transA, cfg.transB);
                    if (cfg.activation != "none") {
                        const std::string actName = cfg.activation;
                        #pragma omp parallel for schedule(static)
                        for (size_t i = 0; i < cpuD.size(); ++i) {
                            cpuD[i] = applyActivation(cpuD[i], actName);
                        }
                    }
                    quantizeRefD(cfg.cdType);
                    cpuD_computed = true;
                    cachedTransA = cfg.transA;
                    cachedTransB = cfg.transB;
                    cachedAType = cfg.aType;
                    cachedBType = cfg.bType;
                    cachedCdType = static_cast<uint32_t>(cfg.cdType);
                    cachedActivation = cfg.activation;
                }
                std::vector<float> gpuResult;
                downloadD(cfg.cdType, gpuResult);
                float atol = (cfg.aType == 5 || cfg.bType == 5 || cfg.cdType == 2) ? 5e-2f : ((cfg.aType == 2 || cfg.aType == 4 || cfg.aType == 6 || cfg.cdType == 1) ? 2e-2f : ((cfg.aType == 1) ? 1e-2f : 1e-3f));
                size_t kMismatches = 0;
                for (size_t i = 0; i < gpuResult.size(); ++i) {
                    if (!almostEqual(gpuResult[i], cpuD[i], atol)) {
                        if (kMismatches < 5) {
                            std::cout << "    Mismatch at " << i << " (r=" << (i % m) << ", c=" << (i / m) << "): GPU=" << gpuResult[i] << " CPU=" << cpuD[i] << "\n";
                        }
                        ++kMismatches;
                    }
                }
                if (kMismatches > 0) {
                    std::cout << "  [VALIDATION FAILED] " << kName << ": " << kMismatches << " mismatches\n";
                    numMismatches += kMismatches;
                } else {
                    std::cout << "  [VALIDATION PASSED] " << kName << "\n";
                }
            }

            if (avgMs < minDur) {
                minDur = avgMs;
                maxGflops = gf;
                bestKernel = kName;
            }
        }
        std::cout << "\n[BEST] " << bestKernel << " | " << minDur << " ms | " << maxGflops << " Gflops\n";
    } else {
        // Single kernel execution
        AsmKernelConfig gemmConfig;
        if (allConfigs.count(targetKernel)) {
            gemmConfig = allConfigs[targetKernel];
        } else if (!allConfigs.empty()) {
            gemmConfig = allConfigs.begin()->second;
        }

        hipFunction_t func;
        err = hipModuleGetFunction(&func, mod, targetKernel.c_str());
        if (err != hipSuccess) {
            err = hipModuleGetFunction(&func, mod, "generated_gemm");
            if (err != hipSuccess) {
                std::cerr << "Failed to find kernel function: " << targetKernel << '\n';
                return -1;
            }
        }

        (void)hipMemset(gpuD, 0, sizeof(float) * m * n);
        if (initConst && !validation) {
            (void)hipMemset(gpuA, (gemmConfig.aType == 2 || gemmConfig.aType == 6) ? 0x3f : 0x3c, allocBytesA);
            (void)hipMemset(gpuB, (gemmConfig.bType == 2 || gemmConfig.bType == 6) ? 0x3f : 0x3c, allocBytesB);
        } else {
            uploadMatrix(gpuA, gemmConfig.aType, m * k, true);
            uploadMatrix(gpuB, gemmConfig.bType, n * k, false);
            if (beta != 0.0f) uploadC(gemmConfig.cdType);
        }
        auto [skTiles, skWgs] = computeStreamKParams(gemmConfig, m, n, k, numCUs, streamK);
        if (skWgs > 0) {
            std::cout << "[STREAM_K] skTiles=" << skTiles << ", skWgs=" << skWgs << '\n';
        }
        const uint32_t kTiles = (k + gemmConfig.depthK - 1) / gemmConfig.depthK;
        const uint32_t effSplitK = (skWgs > 0) ? 1u : std::max<uint32_t>(1, std::min<uint32_t>(splitK, kTiles));
        void *pass1Out = (effSplitK > 1) ? gpuWorkspace : gpuD;
        auto asmKernArgs = makeKernelArguments(gemmConfig, gpuA, gpuB, gpuC, pass1Out, alpha, beta, m, n, k, effSplitK, gpuSkWorkspace, gpuSkFlags, skTiles, skWgs);
        int actType = parseActType(gemmConfig.activation);
        for (uint32_t i = 0; i < numWarmupRuns; ++i) {
            (void)launchASMKernel(func, asmKernArgs);
            if (effSplitK > 1) {
                hipLaunchKernelGGL(splitk_reduce_kernel, dim3(reduceBlocks), dim3(256), 0, nullptr, gpuWorkspace, gpuC, gpuD, totalElems, effSplitK, alpha, beta, gemmConfig.cdType, actType);
            }
        }
        err = hipDeviceSynchronize();
        err = hipEventRecord(start);
        for (uint32_t i = 0; i < numRuns; ++i) {
            (void)launchASMKernel(func, asmKernArgs);
            if (effSplitK > 1) {
                hipLaunchKernelGGL(splitk_reduce_kernel, dim3(reduceBlocks), dim3(256), 0, nullptr, gpuWorkspace, gpuC, gpuD, totalElems, effSplitK, alpha, beta, gemmConfig.cdType, actType);
            }
        }
        err = hipEventRecord(stop);
        err = hipDeviceSynchronize();
        err = hipEventElapsedTime(&dur, start, stop);
        float bw = (gemmConfig.aType == 1) ? memBwGiB<__half, __half, float>(m, n, k, dur / numRuns)
                                           : (gemmConfig.aType == 2 ? memBwGiB<Bf16, Bf16, float>(m, n, k, dur / numRuns)
                                                                  : ((gemmConfig.aType == 3 || gemmConfig.aType == 4 || gemmConfig.aType == 5) ? memBwGiB<Fp8E4M3Fnuz, Fp8E4M3Fnuz, float>(m, n, k, dur / numRuns)
                                                                                                                                            : memBwGiB<float, float, float>(m, n, k, dur / numRuns)));
        std::cout << "ASM gemm: " << dur / numRuns << " ms\n"
                  << "Gflops: " << gflops(m, n, k, dur / numRuns) << '\n'
                  << "GiB/s: " << bw << '\n';

        if (validation) {
            runCpuGemm(gemmConfig.aType, gemmConfig.bType, gemmConfig.cdType, gemmConfig.transA, gemmConfig.transB);
            if (gemmConfig.activation != "none") {
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < cpuD.size(); ++i) {
                    cpuD[i] = applyActivation(cpuD[i], gemmConfig.activation);
                }
            }
            quantizeRefD(gemmConfig.cdType);
            std::vector<float> gpuResult;
            downloadD(gemmConfig.cdType, gpuResult);
            float atol = (gemmConfig.aType == 5 || gemmConfig.bType == 5 || gemmConfig.cdType == 2) ? 5e-2f : ((gemmConfig.aType == 2 || gemmConfig.aType == 4 || gemmConfig.aType == 6 || gemmConfig.cdType == 1) ? 2e-2f : ((gemmConfig.aType == 1) ? 1e-2f : 1e-3f));
            for (size_t i = 0; i < gpuResult.size(); ++i) {
                if (!almostEqual(gpuResult[i], cpuD[i], atol)) {
                    if (numMismatches < 10) {
                        std::cout << "gpu & cpu results mismatched at index: " << i << '\n';
                        std::cout << gpuResult[i] << " != " << cpuD[i] << '\n';
                    }
                    ++numMismatches;
                }
            }
            std::cout << "# of mismatches: " << numMismatches << "/" << m * n << '\n';
        }
    }

    err = hipEventDestroy(start);
    err = hipEventDestroy(stop);
    err = hipModuleUnload(mod);
    err = hipFree(gpuA);
    err = hipFree(gpuB);
    err = hipFree(gpuC);
    err = hipFree(gpuD);
    if (gpuWorkspace) {
        err = hipFree(gpuWorkspace);
    }
    if (gpuSkWorkspace) {
        err = hipFree(gpuSkWorkspace);
    }
    if (gpuSkFlags) {
        err = hipFree(gpuSkFlags);
    }
    return numMismatches ? -1 : 0;
}