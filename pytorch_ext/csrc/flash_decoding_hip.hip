#include <torch/extension.h>
#include <ATen/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>

namespace {

constexpr int kWave = 32;
constexpr int kWaves = 4;

struct CacheView {
    const void* key;
    const void* value;
    int64_t batch_stride_k, head_stride_k, token_stride_k;
    int64_t batch_stride_v, head_stride_v, token_stride_v;
    int heads, pages, page_size, table_width;
    const int32_t* table;
    const int32_t* lengths;
};

template <typename T>
__device__ __forceinline__ float to_float(T value) {
    return static_cast<float>(value);
}

template <typename T, int D>
__device__ __forceinline__ void load_row(const void* data, int64_t base, int lane, float (&out)[D / kWave]) {
    const auto* ptr = static_cast<const T*>(data) + base + lane * (D / kWave);
    if constexpr (std::is_same_v<T, uint8_t>) {
        #pragma unroll
        for (int i = 0; i < D / kWave; i += 2) {
            uint16_t bits = static_cast<uint16_t>(ptr[i]) | (static_cast<uint16_t>(ptr[i + 1]) << 8);
            auto values = __builtin_amdgcn_cvt_pk_f32_fp8(bits, false);
            out[i] = values[0];
            out[i + 1] = values[1];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < D / kWave; ++i) out[i] = to_float(ptr[i]);
    }
}

template <typename Q, typename KV, int D, bool Paged>
__global__ void split_attention(
    const Q* q, CacheView cache, float* parts, Q* output, int q_heads,
    int length, int window, float scale, float value_scale, float softcap
) {
    const int batch = blockIdx.z;
    const int head = blockIdx.y;
    const int kv_head = head / (q_heads / cache.heads);
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int q_row = batch * q_heads + head;
    const int seq = cache.lengths ? max(0, min(length, cache.lengths[batch])) : length;
    const int start = window > 0 ? max(0, seq - window) : 0;
    const int chunk = (seq - start + gridDim.x - 1) / gridDim.x;
    const int begin = start + blockIdx.x * chunk;
    const int end = min(seq, begin + chunk);

    float query[D / kWave], acc[D / kWave] = {};
    load_row<Q, D>(q, static_cast<int64_t>(q_row) * D, lane, query);
    float row_max = -INFINITY;
    float denom = 0.0f;
    for (int token = begin + wave; token < end; token += kWaves) {
        int page = batch;
        int row = token;
        if constexpr (Paged) {
            page = cache.table[static_cast<int64_t>(batch) * cache.table_width + token / cache.page_size];
            if (page < 0 || page >= cache.pages) continue;
            row = token % cache.page_size;
        }
        const int64_t k_offset = page * cache.batch_stride_k + kv_head * cache.head_stride_k + row * cache.token_stride_k;
        const int64_t v_offset = page * cache.batch_stride_v + kv_head * cache.head_stride_v + row * cache.token_stride_v;
        float key[D / kWave], value[D / kWave];
        load_row<KV, D>(cache.key, k_offset, lane, key);
        load_row<KV, D>(cache.value, v_offset, lane, value);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < D / kWave; ++i) dot = fmaf(query[i], key[i], dot);
        #pragma unroll
        for (int off = kWave / 2; off > 0; off /= 2) dot += __shfl_xor(dot, off, kWave);
        dot *= scale;
        if (softcap > 0) dot = softcap * tanhf(dot / softcap);
        constexpr float log2e = 1.4426950408889634f;
        dot *= log2e;
        const float next_max = fmaxf(row_max, dot);
        const float prev = exp2f(row_max - next_max);
        const float prob = exp2f(dot - next_max);
        denom = fmaf(denom, prev, prob);
        #pragma unroll
        for (int i = 0; i < D / kWave; ++i) acc[i] = fmaf(prob, value[i], acc[i] * prev);
        row_max = next_max;
    }

    __shared__ float wave_parts[kWaves][D];
    __shared__ float wave_max[kWaves], wave_denom[kWaves];
    if (lane == 0) {
        wave_max[wave] = row_max;
        wave_denom[wave] = denom;
    }
    #pragma unroll
    for (int i = 0; i < D / kWave; ++i) wave_parts[wave][lane * (D / kWave) + i] = acc[i];
    __syncthreads();

    if (wave == 0) {
        float max_score = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) max_score = fmaxf(max_score, wave_max[w]);
        float weights[kWaves], sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            weights[w] = wave_denom[w] > 0 ? exp2f(wave_max[w] - max_score) : 0.0f;
            sum = fmaf(weights[w], wave_denom[w], sum);
        }
        float* split = parts ? parts + (static_cast<int64_t>(q_row) * gridDim.x + blockIdx.x) * (D + 2) : nullptr;
        if (split && lane == 0) {
            split[D] = max_score;
            split[D + 1] = sum;
        }
        #pragma unroll
        for (int i = 0; i < D / kWave; ++i) {
            int d = lane * (D / kWave) + i;
            float res = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) res = fmaf(weights[w], wave_parts[w][d], res);
            if (split) split[d] = res;
            else output[q_row * D + d] = Q(sum > 0 ? res * (value_scale / sum) : 0.0f);
        }
    }
}

template <typename Q, int D>
__global__ void merge_attention(const float* parts, Q* output, int splits, float value_scale) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float* p = parts + static_cast<int64_t>(row) * splits * (D + 2);
    float max_score = -INFINITY;
    for (int s = lane; s < splits; s += kWave) max_score = fmaxf(max_score, p[s * (D + 2) + D]);
    #pragma unroll
    for (int off = kWave / 2; off > 0; off /= 2) max_score = fmaxf(max_score, __shfl_xor(max_score, off, kWave));
    float sum = 0.0f, acc[D / kWave] = {};
    for (int s = 0; s < splits; ++s) {
        const float* split = p + s * (D + 2);
        if (split[D + 1] == 0) continue;
        const float w = exp2f(split[D] - max_score);
        sum = fmaf(w, split[D + 1], sum);
        #pragma unroll
        for (int i = 0; i < D / kWave; ++i) acc[i] = fmaf(w, split[lane * (D / kWave) + i], acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < D / kWave; ++i) {
        output[row * D + lane * (D / kWave) + i] = Q(sum > 0 ? acc[i] * (value_scale / sum) : 0.0f);
    }
}

template <typename Q, typename KV, int D>
void launch(const at::Tensor& q, CacheView cache, at::Tensor& out, int splits, int length,
            int window, float scale, float value_scale, float softcap, hipStream_t stream) {
    at::Tensor workspace;
    float* parts = nullptr;
    if (splits > 1) {
        workspace = at::empty({q.size(0), q.size(1), splits, D + 2}, q.options().dtype(at::kFloat));
        parts = workspace.data_ptr<float>();
    }
    auto fn = cache.table ? split_attention<Q, KV, D, true> : split_attention<Q, KV, D, false>;
    const auto* query = static_cast<const Q*>(q.data_ptr());
    auto* output = static_cast<Q*>(out.data_ptr());
    hipLaunchKernelGGL(fn, dim3(splits, q.size(1), q.size(0)), dim3(kWave * kWaves), 0, stream,
                       query, cache, parts, output, static_cast<int>(q.size(1)), length,
                       window, scale, value_scale, softcap);
    if (splits > 1) {
        hipLaunchKernelGGL((merge_attention<Q, D>), dim3(q.size(0) * q.size(1)), dim3(kWave), 0, stream,
                           parts, output, splits, value_scale);
    }
}

template <typename Q, typename KV>
void launch_dim(const at::Tensor& q, CacheView cache, at::Tensor& out, int splits, int length,
                int window, float scale, float value_scale, float softcap, hipStream_t stream) {
    auto fn = q.size(3) == 64 ? launch<Q, KV, 64> :
              q.size(3) == 128 ? launch<Q, KV, 128> : launch<Q, KV, 256>;
    fn(q, cache, out, splits, length, window, scale, value_scale, softcap, stream);
}

at::Tensor flash_decode(
    const at::Tensor& query, const at::Tensor& k, const at::Tensor& v,
    const std::optional<at::Tensor>& table_arg, const std::optional<at::Tensor>& lengths_arg,
    int64_t length, int64_t splits, int64_t window, double k_scale, double v_scale,
    double scale, double softcap
) {
    TORCH_CHECK(query.is_cuda() && k.device() == query.device() && v.device() == query.device(),
                "Q, K, V must be on the same ROCm device");
    const auto q_type = query.scalar_type();
    bool fp8 = k.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK((q_type == at::kBFloat16 || q_type == at::kHalf) &&
                k.scalar_type() == v.scalar_type() && (k.scalar_type() == q_type || fp8),
                "expected BF16/FP16 Q with matching KV or OCP E4M3 KV");
    TORCH_CHECK(query.dim() == 4 && query.size(2) == 1 && k.dim() == 4 && k.sizes() == v.sizes(),
                "expected [B,H,1,D] queries and matching 4D K/V");
    const auto d = query.size(3);
    const auto batch = query.size(0);
    const auto heads = query.size(1);
    TORCH_CHECK(d == k.size(3) && (d == 64 || d == 128 || d == 256) && k.size(1) > 0 &&
                heads > 0 && heads % k.size(1) == 0 && batch > 0 && batch < 65536 && heads < 65536,
                "invalid head dimension, GQA ratio, or batch size");
    TORCH_CHECK(k.stride(3) == 1 && v.stride(3) == 1, "K/V head dimensions must be contiguous");
    TORCH_CHECK(splits >= 0 && splits <= 256 && window >= 0 && window <= INT_MAX &&
                scale >= 0 && softcap >= 0, "invalid splits, window, scale, or softcap");
    const at::DeviceGuard guard(query.device());
    at::Tensor table, lengths;
    int64_t capacity = k.size(2);
    if (table_arg) {
        TORCH_CHECK(table_arg->dim() == 2 && table_arg->size(0) == batch &&
                    table_arg->scalar_type() == at::kInt && table_arg->device() == query.device() &&
                    lengths_arg.has_value() && k.size(2) > 0, "invalid page table or missing sequence lengths");
        table = table_arg->contiguous();
        capacity *= table.size(1);
    } else {
        TORCH_CHECK(k.size(0) == batch, "KV cache batch does not match Q");
    }
    if (lengths_arg) {
        TORCH_CHECK(lengths_arg->dim() == 1 && lengths_arg->size(0) == batch &&
                    lengths_arg->scalar_type() == at::kInt && lengths_arg->device() == query.device(),
                    "sequence lengths must be GPU int32 [B]");
        lengths = lengths_arg->contiguous();
    }
    if (length == -1) length = capacity;
    TORCH_CHECK(length > 0 && length <= capacity && length <= INT_MAX, "invalid KV length");
    if (splits == 0) {
        const auto visible = window > 0 ? std::min(length, window) : length;
        splits = std::clamp<int64_t>((visible + 127) / 128, 1, 128);
    }
    CacheView view{
        k.data_ptr(), v.data_ptr(), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), static_cast<int>(k.size(1)),
        static_cast<int>(k.size(0)), static_cast<int>(k.size(2)),
        table.defined() ? static_cast<int>(table.size(1)) : 0,
        table.defined() ? table.data_ptr<int32_t>() : nullptr,
        lengths.defined() ? lengths.data_ptr<int32_t>() : nullptr
    };
    const auto q = query.contiguous();
    auto out = at::empty(q.sizes(), q.options());
    auto stream = c10::hip::getCurrentHIPStream(q.get_device()).stream();
    const float score_scale = (scale > 0 ? scale : 1.0 / std::sqrt(d)) * k_scale;
    if (q_type == at::kBFloat16) {
        auto fn = fp8 ? launch_dim<hip_bfloat16, uint8_t> : launch_dim<hip_bfloat16, hip_bfloat16>;
        fn(q, view, out, splits, length, window, score_scale, v_scale, softcap, stream);
    } else {
        auto fn = fp8 ? launch_dim<__half, uint8_t> : launch_dim<__half, __half>;
        fn(q, view, out, splits, length, window, score_scale, v_scale, softcap, stream);
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, hipGetErrorString(error));
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(amdgpu_arch_fused, m) {
    m.def("flash_decode(Tensor q, Tensor k, Tensor v, Tensor? table, Tensor? lengths, int length, int splits, int window, float k_scale, float v_scale, float scale, float softcap) -> Tensor");
}

TORCH_LIBRARY_IMPL(amdgpu_arch_fused, CUDA, m) {
    m.impl("flash_decode", &flash_decode);
}
