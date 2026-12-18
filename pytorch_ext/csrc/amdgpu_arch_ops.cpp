#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace {

constexpr int kMaxDevices = 16;
constexpr float kLog2E = 1.4426950408889634f;

#define HIP_DRV_CHECK(call)                                                   \
    do {                                                                      \
        hipError_t err__ = (call);                                            \
        TORCH_CHECK(                                                          \
            err__ == hipSuccess,                                              \
            "HIP error in amdgpu_arch_cpp_ops: ",                             \
            hipGetErrorString(err__),                                         \
            " (", static_cast<int>(err__), ")"                                \
        );                                                                    \
    } while (0)

struct Fa2KernArgs {
    uint64_t q;
    uint64_t k;
    uint64_t v;
    uint64_t o;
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

struct FdSplitKernArgs {
    uint64_t q;
    uint64_t k;
    uint64_t v;
    uint64_t po;
    uint64_t pm;
    uint64_t pl;
    uint32_t seq_kv;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    uint32_t num_splits;
    float scale_log2e;
    float v_scale;
    float softcap_log2e;
    float two_over_softcap;
};
static_assert(sizeof(FdSplitKernArgs) == 80, "FdSplitKernArgs must be 80 bytes");

struct FdReduceKernArgs {
    uint64_t po;
    uint64_t pm;
    uint64_t pl;
    uint64_t o;
    uint32_t num_heads_q;
    uint32_t num_splits;
    uint32_t head_dim;
    uint32_t pad;
};
static_assert(sizeof(FdReduceKernArgs) == 48, "FdReduceKernArgs must be 48 bytes");

struct FdPagedSplitKernArgs {
    uint64_t q;
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t po;
    uint64_t pm;
    uint64_t pl;
    uint64_t block_table;
    uint64_t seq_lens;
    uint32_t max_num_blocks;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    uint32_t num_splits;
    float scale_log2e;
    float v_scale;
    float softcap_log2e;
    float two_over_softcap;
};
static_assert(sizeof(FdPagedSplitKernArgs) == 96, "FdPagedSplitKernArgs must be 96 bytes");

struct FdWorkspace {
    at::Tensor po;
    at::Tensor pm;
    at::Tensor pl;
};

std::unordered_map<std::string, hipModule_t> g_modules;
hipFunction_t g_fa2_funcs[kMaxDevices][3][3] = {};
int g_fa2_block_r[kMaxDevices][3][3] = {};
int g_fa2_block_x[kMaxDevices][3][3] = {};
hipFunction_t g_fa2_small_funcs[kMaxDevices][3][3] = {};
int g_fa2_small_block_r[kMaxDevices][3][3] = {};
int g_fa2_small_block_x[kMaxDevices][3][3] = {};
hipFunction_t g_fd_split_funcs[kMaxDevices][3][2][3][2] = {};
hipFunction_t g_fd_reduce_funcs[kMaxDevices][3][2][3][2] = {};
int g_fd_split_block_x[kMaxDevices][3][2][3][2] = {};
int g_fd_reduce_block_x[kMaxDevices][3][2][3][2] = {};
hipFunction_t g_fd_paged_split_funcs[kMaxDevices][3][2][3][2] = {};
hipFunction_t g_fd_paged_reduce_funcs[kMaxDevices][3][2][3][2] = {};
int g_fd_paged_split_block_x[kMaxDevices][3][2][3][2] = {};
int g_fd_paged_reduce_block_x[kMaxDevices][3][2][3][2] = {};
std::unordered_map<uint64_t, FdWorkspace> g_fd_workspaces;

inline int head_dim_to_idx(int64_t head_dim) {
    if (head_dim == 64) return 0;
    if (head_dim == 128) return 1;
    if (head_dim == 256) return 2;
    TORCH_CHECK(false, "Unsupported head_dim=", head_dim, ", expected 64, 128, or 256");
}

inline int scalar_type_to_idx(at::ScalarType st) {
    if (st == at::kHalf) return 0;
    if (st == at::kBFloat16) return 1;
    if (st == at::kFloat8_e4m3fnuz || st == at::kFloat8_e4m3fn) return 2;
    TORCH_CHECK(false, "Unsupported dtype ", st, " for amdgpu_arch ops");
}

hipModule_t load_module_cached(int dev_idx, const std::string& co_path) {
    std::string key = std::to_string(dev_idx) + ":" + co_path;
    auto it = g_modules.find(key);
    if (it != g_modules.end()) {
        return it->second;
    }
    hipModule_t mod = nullptr;
    HIP_DRV_CHECK(hipModuleLoad(&mod, co_path.c_str()));
    g_modules.emplace(std::move(key), mod);
    return mod;
}

inline void launch_hip_func(
    hipFunction_t fn,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    void* args_ptr,
    size_t args_size,
    hipStream_t stream
) {
    void* extra[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, args_ptr,
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &args_size,
        HIP_LAUNCH_PARAM_END
    };
    HIP_DRV_CHECK(hipModuleLaunchKernel(
        fn, gx, gy, gz, bx, by, bz, 0, stream, nullptr, extra
    ));
}

inline int64_t choose_num_splits_cpp(int64_t batch, int64_t num_heads_q, int64_t seq_kv) {
    constexpr int64_t candidates[] = {32, 16, 8, 4, 2, 1};
    for (int64_t s : candidates) {
        if ((seq_kv / s) >= 64 && (batch * num_heads_q * (s / 2)) < 512) {
            return s;
        }
    }
    return 1;
}

inline uint64_t pack_ws_key(
    int64_t dev_idx, int64_t batch, int64_t num_heads_q, int64_t splits, int64_t head_dim
) {
    return (static_cast<uint64_t>(dev_idx & 0xF) << 56)
         | (static_cast<uint64_t>(batch & 0xFFFF) << 40)
         | (static_cast<uint64_t>(num_heads_q & 0xFFF) << 28)
         | (static_cast<uint64_t>(splits & 0xFF) << 20)
         | static_cast<uint64_t>(head_dim & 0xFFFFF);
}

void register_fa2_kernel(
    int64_t dev_idx,
    int64_t head_dim,
    int64_t dtype_idx,
    int64_t block_r,
    int64_t block_x,
    const std::string& co_path,
    const std::string& kernel_name
) {
    TORCH_CHECK(dev_idx >= 0 && dev_idx < kMaxDevices, "Invalid dev_idx=", dev_idx);
    TORCH_CHECK(dtype_idx >= 0 && dtype_idx < 3, "Invalid dtype_idx=", dtype_idx);
    int d_idx = head_dim_to_idx(head_dim);
    hipModule_t mod = load_module_cached(static_cast<int>(dev_idx), co_path);
    hipFunction_t fn = nullptr;
    HIP_DRV_CHECK(hipModuleGetFunction(&fn, mod, kernel_name.c_str()));
    g_fa2_funcs[dev_idx][d_idx][dtype_idx] = fn;
    g_fa2_block_r[dev_idx][d_idx][dtype_idx] = static_cast<int>(block_r);
    g_fa2_block_x[dev_idx][d_idx][dtype_idx] = static_cast<int>(block_x);
}

void register_fa2_small_kernel(
    int64_t dev_idx,
    int64_t head_dim,
    int64_t dtype_idx,
    int64_t block_r,
    int64_t block_x,
    const std::string& co_path,
    const std::string& kernel_name
) {
    TORCH_CHECK(dev_idx >= 0 && dev_idx < kMaxDevices, "Invalid dev_idx=", dev_idx);
    TORCH_CHECK(dtype_idx >= 0 && dtype_idx < 3, "Invalid dtype_idx=", dtype_idx);
    int d_idx = head_dim_to_idx(head_dim);
    hipModule_t mod = load_module_cached(static_cast<int>(dev_idx), co_path);
    hipFunction_t fn = nullptr;
    HIP_DRV_CHECK(hipModuleGetFunction(&fn, mod, kernel_name.c_str()));
    g_fa2_small_funcs[dev_idx][d_idx][dtype_idx] = fn;
    g_fa2_small_block_r[dev_idx][d_idx][dtype_idx] = static_cast<int>(block_r);
    g_fa2_small_block_x[dev_idx][d_idx][dtype_idx] = static_cast<int>(block_x);
}

inline int gqa_group_to_idx(int64_t gqa_group_size) {
    if (gqa_group_size == 1) return 0;
    if (gqa_group_size == 4) return 1;
    TORCH_CHECK(false, "Unsupported gqa_group_size=", gqa_group_size, ", expected 1 or 4");
}

void register_fd_kernel(
    int64_t dev_idx,
    int64_t head_dim,
    int64_t q_dtype_idx,
    int64_t kv_dtype_idx,
    int64_t gqa_group_size,
    const std::string& co_path,
    const std::string& split_name,
    const std::string& reduce_name,
    int64_t split_block_x = 256,
    int64_t reduce_block_x = 64
) {
    TORCH_CHECK(dev_idx >= 0 && dev_idx < kMaxDevices, "Invalid dev_idx=", dev_idx);
    TORCH_CHECK(q_dtype_idx >= 0 && q_dtype_idx < 2, "Invalid q_dtype_idx=", q_dtype_idx);
    TORCH_CHECK(kv_dtype_idx >= 0 && kv_dtype_idx < 3, "Invalid kv_dtype_idx=", kv_dtype_idx);
    int d_idx = head_dim_to_idx(head_dim);
    int g_idx = gqa_group_to_idx(gqa_group_size);
    hipModule_t mod = load_module_cached(static_cast<int>(dev_idx), co_path);
    hipFunction_t fn_split = nullptr;
    hipFunction_t fn_reduce = nullptr;
    HIP_DRV_CHECK(hipModuleGetFunction(&fn_split, mod, split_name.c_str()));
    HIP_DRV_CHECK(hipModuleGetFunction(&fn_reduce, mod, reduce_name.c_str()));
    g_fd_split_funcs[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] = fn_split;
    g_fd_reduce_funcs[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] = fn_reduce;
    g_fd_split_block_x[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] =
        static_cast<int>(split_block_x > 0 ? split_block_x : 256);
    g_fd_reduce_block_x[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] =
        static_cast<int>(reduce_block_x > 0 ? reduce_block_x : 64);
}

void register_fd_paged_kernel(
    int64_t dev_idx,
    int64_t head_dim,
    int64_t q_dtype_idx,
    int64_t kv_dtype_idx,
    int64_t gqa_group_size,
    const std::string& co_path,
    const std::string& split_name,
    const std::string& reduce_name,
    int64_t split_block_x = 256,
    int64_t reduce_block_x = 64
) {
    TORCH_CHECK(dev_idx >= 0 && dev_idx < kMaxDevices, "Invalid dev_idx=", dev_idx);
    TORCH_CHECK(q_dtype_idx >= 0 && q_dtype_idx < 2, "Invalid q_dtype_idx=", q_dtype_idx);
    TORCH_CHECK(kv_dtype_idx >= 0 && kv_dtype_idx < 3, "Invalid kv_dtype_idx=", kv_dtype_idx);
    int d_idx = head_dim_to_idx(head_dim);
    int g_idx = gqa_group_to_idx(gqa_group_size);
    hipModule_t mod = load_module_cached(static_cast<int>(dev_idx), co_path);
    hipFunction_t fn_split = nullptr;
    hipFunction_t fn_reduce = nullptr;
    HIP_DRV_CHECK(hipModuleGetFunction(&fn_split, mod, split_name.c_str()));
    HIP_DRV_CHECK(hipModuleGetFunction(&fn_reduce, mod, reduce_name.c_str()));
    g_fd_paged_split_funcs[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] = fn_split;
    g_fd_paged_reduce_funcs[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] = fn_reduce;
    g_fd_paged_split_block_x[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] =
        static_cast<int>(split_block_x > 0 ? split_block_x : 256);
    g_fd_paged_reduce_block_x[dev_idx][d_idx][q_dtype_idx][kv_dtype_idx][g_idx] =
        static_cast<int>(reduce_block_x > 0 ? reduce_block_x : 64);
}

at::Tensor flash_attention_cuda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool causal,
    int64_t window_size,
    int64_t causal_offset,
    double softcap,
    double scale
) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "Expected 4D [B, H, S, D] tensors");
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device(),
                "Q, K, V must be on the same GPU device");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
                "Q, K, V dtypes must match");

    const int64_t batch = q.size(0);
    const int64_t num_heads_q = q.size(1);
    const int64_t seq_q = q.size(2);
    const int64_t head_dim = q.size(3);
    const int64_t num_heads_kv = k.size(1);
    const int64_t seq_kv = k.size(2);
    TORCH_CHECK(k.size(0) == batch && v.size(0) == batch, "Batch mismatch");
    TORCH_CHECK(v.size(1) == num_heads_kv && v.size(2) == seq_kv, "K/V shape mismatch");
    TORCH_CHECK(k.size(3) == head_dim && v.size(3) == head_dim, "Head dim mismatch");
    TORCH_CHECK(num_heads_q % num_heads_kv == 0, "num_heads_q must be divisible by num_heads_kv");

    const int dev_idx = q.get_device();
    TORCH_CHECK(dev_idx >= 0 && dev_idx < kMaxDevices, "Invalid device index");
    const int d_idx = head_dim_to_idx(head_dim);
    const int dt_idx = scalar_type_to_idx(q.scalar_type());
    hipFunction_t fn = g_fa2_funcs[dev_idx][d_idx][dt_idx];
    TORCH_CHECK(fn != nullptr, "FA2 kernel not registered for dev=", dev_idx,
                " head_dim=", head_dim, " dtype_idx=", dt_idx);

    at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    at::Tensor k_c = k.is_contiguous() ? k : k.contiguous();
    at::Tensor v_c = v.is_contiguous() ? v : v.contiguous();
    at::ScalarType out_st = (dt_idx == 2) ? at::kHalf : q.scalar_type();
    at::Tensor o = at::empty({batch, num_heads_q, seq_q, head_dim}, q.options().dtype(out_st));

    const float eff_scale = (scale > 0.0)
        ? static_cast<float>(scale)
        : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const float sc_log2e = (softcap > 0.0) ? (static_cast<float>(softcap) * kLog2E) : 0.0f;
    const float two_over_sc = (softcap > 0.0) ? (2.0f / static_cast<float>(softcap)) : 0.0f;
    Fa2KernArgs args{
        reinterpret_cast<uint64_t>(q_c.data_ptr()),
        reinterpret_cast<uint64_t>(k_c.data_ptr()),
        reinterpret_cast<uint64_t>(v_c.data_ptr()),
        reinterpret_cast<uint64_t>(o.data_ptr()),
        static_cast<uint32_t>(seq_q),
        static_cast<uint32_t>(seq_kv),
        static_cast<uint32_t>(num_heads_q),
        static_cast<uint32_t>(num_heads_kv),
        eff_scale * kLog2E,
        static_cast<uint32_t>(causal ? 1 : 0),
        static_cast<uint32_t>(window_size > 0 ? window_size : 0),
        static_cast<uint32_t>(causal_offset > 0 ? causal_offset : 0),
        sc_log2e,
        two_over_sc
    };

    hipStream_t stream = at::hip::getCurrentHIPStream(dev_idx).stream();
    int64_t block_r = g_fa2_block_r[dev_idx][d_idx][dt_idx] > 0 ? g_fa2_block_r[dev_idx][d_idx][dt_idx] : 64;
    int64_t block_x = g_fa2_block_x[dev_idx][d_idx][dt_idx] > 0 ? g_fa2_block_x[dev_idx][d_idx][dt_idx] : 256;
    if (causal && g_fa2_small_funcs[dev_idx][d_idx][dt_idx] != nullptr) {
        const int64_t large_wgs = batch * num_heads_q * ((seq_q + block_r - 1) / block_r);
        const int64_t wg_thresh = (dt_idx == 2) ? 1024 : 512;
        if (large_wgs <= wg_thresh) {
            fn = g_fa2_small_funcs[dev_idx][d_idx][dt_idx];
            block_r = g_fa2_small_block_r[dev_idx][d_idx][dt_idx];
            block_x = g_fa2_small_block_x[dev_idx][d_idx][dt_idx];
        }
    }
    const uint32_t num_q_blks = static_cast<uint32_t>((seq_q + block_r - 1) / block_r);
    launch_hip_func(
        fn,
        static_cast<uint32_t>(num_heads_q), static_cast<uint32_t>(batch), num_q_blks,
        static_cast<uint32_t>(block_x), 1, 1,
        &args, sizeof(args), stream
    );
    return o;
}

at::Tensor launch_flash_decoding_impl(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    int kv_dtype_idx,
    double k_scale,
    double v_scale,
    int64_t num_splits,
    double softcap,
    double scale
) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "Expected 4D [B, H, S, D] tensors");
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device(),
                "Q, K, V must be on the same GPU device");

    const int64_t batch = q.size(0);
    const int64_t num_heads_q = q.size(1);
    const int64_t seq_q = q.size(2);
    const int64_t head_dim = q.size(3);
    const int64_t num_heads_kv = k.size(1);
    const int64_t seq_kv = k.size(2);
    TORCH_CHECK(seq_q == 1, "flash_decoding requires seq_q == 1");
    TORCH_CHECK(k.size(0) == batch && v.size(0) == batch, "Batch mismatch");
    TORCH_CHECK(v.size(1) == num_heads_kv && v.size(2) == seq_kv, "K/V shape mismatch");
    TORCH_CHECK(k.size(3) == head_dim && v.size(3) == head_dim, "Head dim mismatch");
    TORCH_CHECK(num_heads_q % num_heads_kv == 0, "num_heads_q must be divisible by num_heads_kv");

    const int q_dt_idx = scalar_type_to_idx(q.scalar_type());
    TORCH_CHECK(q_dt_idx == 0 || q_dt_idx == 1, "flash_decoding requires FP16 or BF16 Q");
    if (kv_dtype_idx == 2) {
        TORCH_CHECK((k.scalar_type() == at::kFloat8_e4m3fnuz || k.scalar_type() == at::kFloat8_e4m3fn)
                        && v.scalar_type() == k.scalar_type(),
                    "FP8 KV flash_decoding requires FP8 E4M3 K/V");
    } else {
        TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
                    "Q, K, V dtypes must match");
    }

    const int dev_idx = q.get_device();
    TORCH_CHECK(dev_idx >= 0 && dev_idx < kMaxDevices, "Invalid device index");
    const int d_idx = head_dim_to_idx(head_dim);
    const int gqa_idx = (batch >= 2 && ((num_heads_q / num_heads_kv) % 4 == 0)
        && g_fd_split_funcs[dev_idx][d_idx][q_dt_idx][kv_dtype_idx][1] != nullptr) ? 1 : 0;
    const int64_t gqa_group = (gqa_idx == 1) ? 4 : 1;
    hipFunction_t fn_split = g_fd_split_funcs[dev_idx][d_idx][q_dt_idx][kv_dtype_idx][gqa_idx];
    hipFunction_t fn_reduce = g_fd_reduce_funcs[dev_idx][d_idx][q_dt_idx][kv_dtype_idx][gqa_idx];
    TORCH_CHECK(fn_split != nullptr && fn_reduce != nullptr,
                "FlashDecoding kernel not registered for dev=", dev_idx);

    const int64_t eff_heads = num_heads_q / gqa_group;
    const int64_t splits = (num_splits > 0) ? num_splits : choose_num_splits_cpp(batch, eff_heads, seq_kv);
    at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    at::Tensor k_c = k.is_contiguous() ? k : k.contiguous();
    at::Tensor v_c = v.is_contiguous() ? v : v.contiguous();

    uint64_t ws_key = pack_ws_key(dev_idx, batch, num_heads_q, splits, head_dim);
    auto ws_it = g_fd_workspaces.find(ws_key);
    if (ws_it == g_fd_workspaces.end()) {
        auto f32_opts = q.options().dtype(at::kFloat);
        FdWorkspace ws{
            at::empty({batch, num_heads_q, splits, head_dim}, f32_opts),
            at::empty({batch, num_heads_q, splits}, f32_opts),
            at::empty({batch, num_heads_q, splits}, f32_opts)
        };
        ws_it = g_fd_workspaces.emplace(ws_key, std::move(ws)).first;
    }
    const FdWorkspace& ws = ws_it->second;
    at::Tensor o = at::empty({batch, num_heads_q, 1, head_dim}, q.options());

    hipStream_t stream = at::hip::getCurrentHIPStream(dev_idx).stream();
    const float eff_scale = (scale > 0.0)
        ? static_cast<float>(scale)
        : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const float sc_log2e = (softcap > 0.0) ? (static_cast<float>(softcap) * kLog2E) : 0.0f;
    const float two_over_sc = (softcap > 0.0) ? (2.0f / static_cast<float>(softcap)) : 0.0f;
    FdSplitKernArgs split_args{
        reinterpret_cast<uint64_t>(q_c.data_ptr()),
        reinterpret_cast<uint64_t>(k_c.data_ptr()),
        reinterpret_cast<uint64_t>(v_c.data_ptr()),
        reinterpret_cast<uint64_t>(ws.po.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pm.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pl.data_ptr()),
        static_cast<uint32_t>(seq_kv),
        static_cast<uint32_t>(num_heads_q),
        static_cast<uint32_t>(num_heads_kv),
        static_cast<uint32_t>(splits),
        eff_scale * kLog2E * static_cast<float>(k_scale),
        static_cast<float>(v_scale),
        sc_log2e,
        two_over_sc
    };
    const int split_bx = g_fd_split_block_x[dev_idx][d_idx][q_dt_idx][kv_dtype_idx][gqa_idx];
    const int reduce_bx = g_fd_reduce_block_x[dev_idx][d_idx][q_dt_idx][kv_dtype_idx][gqa_idx];
    launch_hip_func(
        fn_split,
        static_cast<uint32_t>(splits), static_cast<uint32_t>(eff_heads), static_cast<uint32_t>(batch),
        static_cast<uint32_t>(split_bx > 0 ? split_bx : 256), 1, 1,
        &split_args, sizeof(split_args), stream
    );

    FdReduceKernArgs reduce_args{
        reinterpret_cast<uint64_t>(ws.po.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pm.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pl.data_ptr()),
        reinterpret_cast<uint64_t>(o.data_ptr()),
        static_cast<uint32_t>(num_heads_q),
        static_cast<uint32_t>(splits),
        static_cast<uint32_t>(head_dim),
        0
    };
    launch_hip_func(
        fn_reduce,
        1, static_cast<uint32_t>(num_heads_q), static_cast<uint32_t>(batch),
        static_cast<uint32_t>(reduce_bx > 0 ? reduce_bx : 64), 1, 1,
        &reduce_args, sizeof(reduce_args), stream
    );
    return o;
}

at::Tensor flash_decoding_cuda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    int64_t num_splits,
    double softcap,
    double scale
) {
    int kv_dt_idx = scalar_type_to_idx(q.scalar_type());
    return launch_flash_decoding_impl(q, k, v, kv_dt_idx, 1.0, 1.0, num_splits, softcap, scale);
}

at::Tensor flash_decoding_fp8_kv_cuda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    double k_scale,
    double v_scale,
    int64_t num_splits,
    double softcap,
    double scale
) {
    return launch_flash_decoding_impl(q, k, v, 2, k_scale, v_scale, num_splits, softcap, scale);
}

at::Tensor flash_decoding_paged_cuda(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    double k_scale,
    double v_scale,
    int64_t num_splits,
    double softcap,
    double scale
) {
    TORCH_CHECK(q.dim() == 4 && k_cache.dim() == 4 && v_cache.dim() == 4,
                "Expected 4D tensors for q, k_cache, v_cache");
    TORCH_CHECK(block_table.dim() == 2 && seq_lens.dim() == 1,
                "Expected 2D block_table and 1D seq_lens");
    TORCH_CHECK(q.is_cuda() && k_cache.device() == q.device() && v_cache.device() == q.device()
                && block_table.device() == q.device() && seq_lens.device() == q.device(),
                "All tensors must be on the same GPU device");

    const int64_t batch = q.size(0);
    const int64_t num_heads_q = q.size(1);
    const int64_t seq_q = q.size(2);
    const int64_t head_dim = q.size(3);
    const int64_t block_size = k_cache.size(2);
    const int64_t num_heads_kv = k_cache.size(1);
    const int64_t max_num_blocks = block_table.size(1);
    TORCH_CHECK(seq_q == 1, "flash_decoding_paged requires seq_q == 1");
    TORCH_CHECK(block_size == 16, "flash_decoding_paged requires block_size == 16");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes(), "k_cache/v_cache shape mismatch");
    TORCH_CHECK(block_table.size(0) == batch && seq_lens.size(0) == batch, "Batch mismatch");
    TORCH_CHECK(num_heads_q % num_heads_kv == 0, "num_heads_q must be divisible by num_heads_kv");
    TORCH_CHECK(block_table.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt,
                "block_table and seq_lens must be int32");

    const int q_dt_idx = scalar_type_to_idx(q.scalar_type());
    TORCH_CHECK(q_dt_idx == 0 || q_dt_idx == 1, "flash_decoding_paged requires FP16 or BF16 Q");
    const int kv_dt_idx = scalar_type_to_idx(k_cache.scalar_type());
    TORCH_CHECK(v_cache.scalar_type() == k_cache.scalar_type(), "k_cache/v_cache dtype mismatch");

    const int dev_idx = q.get_device();
    TORCH_CHECK(dev_idx >= 0 && dev_idx < kMaxDevices, "Invalid device index");
    const int d_idx = head_dim_to_idx(head_dim);
    const int gqa_idx = (batch >= 2 && ((num_heads_q / num_heads_kv) % 4 == 0)
        && g_fd_paged_split_funcs[dev_idx][d_idx][q_dt_idx][kv_dt_idx][1] != nullptr) ? 1 : 0;
    const int64_t gqa_group = (gqa_idx == 1) ? 4 : 1;
    hipFunction_t fn_split = g_fd_paged_split_funcs[dev_idx][d_idx][q_dt_idx][kv_dt_idx][gqa_idx];
    hipFunction_t fn_reduce = g_fd_paged_reduce_funcs[dev_idx][d_idx][q_dt_idx][kv_dt_idx][gqa_idx];
    TORCH_CHECK(fn_split != nullptr && fn_reduce != nullptr,
                "Paged FlashDecoding kernel not registered for dev=", dev_idx);

    const int64_t approx_seq = max_num_blocks * block_size;
    const int64_t eff_heads = num_heads_q / gqa_group;
    const int64_t splits = (num_splits > 0) ? num_splits : choose_num_splits_cpp(batch, eff_heads, approx_seq);

    at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    at::Tensor k_c = k_cache.is_contiguous() ? k_cache : k_cache.contiguous();
    at::Tensor v_c = v_cache.is_contiguous() ? v_cache : v_cache.contiguous();
    at::Tensor bt_c = block_table.is_contiguous() ? block_table : block_table.contiguous();
    at::Tensor sl_c = seq_lens.is_contiguous() ? seq_lens : seq_lens.contiguous();

    uint64_t ws_key = pack_ws_key(dev_idx, batch, num_heads_q, splits, head_dim);
    auto ws_it = g_fd_workspaces.find(ws_key);
    if (ws_it == g_fd_workspaces.end()) {
        auto f32_opts = q.options().dtype(at::kFloat);
        FdWorkspace ws{
            at::empty({batch, num_heads_q, splits, head_dim}, f32_opts),
            at::empty({batch, num_heads_q, splits}, f32_opts),
            at::empty({batch, num_heads_q, splits}, f32_opts)
        };
        ws_it = g_fd_workspaces.emplace(ws_key, std::move(ws)).first;
    }
    const FdWorkspace& ws = ws_it->second;
    at::Tensor o = at::empty({batch, num_heads_q, 1, head_dim}, q.options());

    hipStream_t stream = at::hip::getCurrentHIPStream(dev_idx).stream();
    const float eff_scale = (scale > 0.0)
        ? static_cast<float>(scale)
        : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const float sc_log2e = (softcap > 0.0) ? (static_cast<float>(softcap) * kLog2E) : 0.0f;
    const float two_over_sc = (softcap > 0.0) ? (2.0f / static_cast<float>(softcap)) : 0.0f;
    FdPagedSplitKernArgs split_args{
        reinterpret_cast<uint64_t>(q_c.data_ptr()),
        reinterpret_cast<uint64_t>(k_c.data_ptr()),
        reinterpret_cast<uint64_t>(v_c.data_ptr()),
        reinterpret_cast<uint64_t>(ws.po.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pm.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pl.data_ptr()),
        reinterpret_cast<uint64_t>(bt_c.data_ptr()),
        reinterpret_cast<uint64_t>(sl_c.data_ptr()),
        static_cast<uint32_t>(max_num_blocks),
        static_cast<uint32_t>(num_heads_q),
        static_cast<uint32_t>(num_heads_kv),
        static_cast<uint32_t>(splits),
        eff_scale * kLog2E * static_cast<float>(k_scale),
        static_cast<float>(v_scale),
        sc_log2e,
        two_over_sc
    };
    const int paged_split_bx = g_fd_paged_split_block_x[dev_idx][d_idx][q_dt_idx][kv_dt_idx][gqa_idx];
    const int paged_reduce_bx = g_fd_paged_reduce_block_x[dev_idx][d_idx][q_dt_idx][kv_dt_idx][gqa_idx];
    launch_hip_func(
        fn_split,
        static_cast<uint32_t>(splits), static_cast<uint32_t>(eff_heads), static_cast<uint32_t>(batch),
        static_cast<uint32_t>(paged_split_bx > 0 ? paged_split_bx : 256), 1, 1,
        &split_args, sizeof(split_args), stream
    );

    FdReduceKernArgs reduce_args{
        reinterpret_cast<uint64_t>(ws.po.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pm.data_ptr()),
        reinterpret_cast<uint64_t>(ws.pl.data_ptr()),
        reinterpret_cast<uint64_t>(o.data_ptr()),
        static_cast<uint32_t>(num_heads_q),
        static_cast<uint32_t>(splits),
        static_cast<uint32_t>(head_dim),
        0
    };
    launch_hip_func(
        fn_reduce,
        1, static_cast<uint32_t>(num_heads_q), static_cast<uint32_t>(batch),
        static_cast<uint32_t>(paged_reduce_bx > 0 ? paged_reduce_bx : 64), 1, 1,
        &reduce_args, sizeof(reduce_args), stream
    );
    return o;
}

}  // namespace

TORCH_LIBRARY(amdgpu_arch, m) {
    m.def("flash_attention(Tensor q, Tensor k, Tensor v, bool causal=False, int window_size=0, int causal_offset=0, float softcap=0.0, float scale=0.0) -> Tensor");
    m.def("flash_decoding(Tensor q, Tensor k, Tensor v, int num_splits=0, float softcap=0.0, float scale=0.0) -> Tensor");
    m.def("flash_decoding_fp8_kv(Tensor q, Tensor k, Tensor v, float k_scale=1.0, float v_scale=1.0, int num_splits=0, float softcap=0.0, float scale=0.0) -> Tensor");
    m.def("flash_decoding_paged(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_table, Tensor seq_lens, float k_scale=1.0, float v_scale=1.0, int num_splits=0, float softcap=0.0, float scale=0.0) -> Tensor");
}

TORCH_LIBRARY_IMPL(amdgpu_arch, CUDA, m) {
    m.impl("flash_attention", &flash_attention_cuda);
    m.impl("flash_decoding", &flash_decoding_cuda);
    m.impl("flash_decoding_fp8_kv", &flash_decoding_fp8_kv_cuda);
    m.impl("flash_decoding_paged", &flash_decoding_paged_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("register_fa2_kernel", &register_fa2_kernel, "Register compiled FA2 .co kernel");
    m.def("register_fa2_small_kernel", &register_fa2_small_kernel, "Register small-grid FA2 .co kernel");
    m.def(
        "register_fd_kernel",
        &register_fd_kernel,
        "Register compiled FlashDecoding .co kernels",
        py::arg("dev_idx"),
        py::arg("head_dim"),
        py::arg("q_dtype_idx"),
        py::arg("kv_dtype_idx"),
        py::arg("gqa_group_size"),
        py::arg("co_path"),
        py::arg("split_name"),
        py::arg("reduce_name"),
        py::arg("split_block_x") = 256,
        py::arg("reduce_block_x") = 64
    );
    m.def(
        "register_fd_paged_kernel",
        &register_fd_paged_kernel,
        "Register compiled Paged FlashDecoding .co kernels",
        py::arg("dev_idx"),
        py::arg("head_dim"),
        py::arg("q_dtype_idx"),
        py::arg("kv_dtype_idx"),
        py::arg("gqa_group_size"),
        py::arg("co_path"),
        py::arg("split_name"),
        py::arg("reduce_name"),
        py::arg("split_block_x") = 256,
        py::arg("reduce_block_x") = 64
    );
}
