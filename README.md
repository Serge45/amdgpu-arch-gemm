# AMD GPU Architecture GEMM (`amdgpu-arch-gemm`)

![Arch](https://img.shields.io/badge/AMD_GPU-CDNA_2_(gfx90a)_%7C_CDNA_3_(gfx942)_%7C_RDNA_4_(gfx1201)-ED1C24?style=flat-square)
![Precision](https://img.shields.io/badge/Precision-W4A16_%7C_INT8_%7C_FP8%2FBF8_%7C_BF16_%7C_FP16_%7C_TF32_%7C_FP32-0071C5?style=flat-square)
![Tests](https://img.shields.io/badge/Unit_Tests-296_Passed-2EA44F?style=flat-square)
![Simulator](https://img.shields.io/badge/Verification-Zero--GPU_Python_VM-8A2BE2?style=flat-square)

An AMD CDNA and RDNA 4 assembly generator, software virtual machine simulator, multi-kernel bundler, and PyTorch/HIP custom op suite for high-performance **GEMM** and **LLM Inference** on **AMD Instinct** (`gfx90a`, `gfx942`) and **AMD Radeon RDNA 4** (`gfx1201`) GPUs. Supports one-line HuggingFace drop-in acceleration (`amdgpu_arch.optimize(model)`) for **Llama 2/3**, **Qwen2/2.5**, **Qwen3 Dense**, **Mistral (SWA)**, and **Gemma-2/Gemma-3** (`head_dim=64/128/256`, `window_size`, `softcap`, `varlen`, and batched left-padded serving), alongside **W4A16 (AWQ)**, **INT8 / FP8 (FNUZ & OCP) / BF8 / BF16 / FP16 / TF32 / FP32** GEMM, **FlashAttention-2**, and **Split-KV / Paged FlashDecoding**.

---

## Headline Performance

| Architecture & Workload | Peak Throughput / Speedup | vs. Vendor Baseline | Numerical Verification |
| :--- | :---: | :---: | :---: |
| **MI300X (`gfx942`) Llama-3-8B `FusedLlamaModel` (BF16)** | **160.1 / 924.4 tok/s** (`B=1 / B=8`) | **3.55x – 4.39x** (Eager) / **4.30x** (Graph) vs. SDPA | Exact (`83/83` greedy tokens) |
| **MI300X (`gfx942`) Llama-3-8B `FusedLlamaModel` (Full FP8 W8A8+FP8KV)** | **191.6 / 1,095.0 tok/s** (`B=1 / B=8`) | **4.23x – 5.28x** (`B=1`) / **2.93x–3.30x** (`B=8`) vs. SDPA | Verified (`max_diff <= 0.031` per-layer) |
| **MI300X (`gfx942`) Llama-3-8B Prefill (TTFT)** (`BF16 / FP8`) | **27,810 / 43,300 tok/s** (`S=4096`) | **1.19x–1.24x** (BF16) / **1.71x–1.86x** (FP8) vs. SDPA | Verified |
| **MI300X (`gfx942`) Qwen2.5-7B-Instruct** (`S=2048`) | **45.86 ms Prefill / 175.2 tok/s Decode** (`FP8`) | **1.66x** Prefill vs. HF SDPA (`1.05x` BF16) | Exact (`32/32` greedy + `batch=3` `cos=1.0000`) |
| **MI300X (`gfx942`) Qwen3-8B** (`QK-Norm`, `S=2048`) | **53.75 ms Prefill / 152.7 tok/s Decode** (`FP8`) | **1.24x** (BF16) / **1.64x** (FP8) Prefill vs. HF SDPA | Exact (`32/32` greedy, `cos=0.9999`) |
| **RX 9070 XT (`gfx1201`) Qwen2.5-7B-Instruct** (`OCP FP8 + FP8KV`) | **65.5 / 64.6 tok/s** (`S=512 / 2048`) | **2.36x – 2.52x** vs. BF16 Eager | Verified (`8.42–8.84 GB` VRAM) |
| **RX 9070 XT (`gfx1201`) Qwen3-8B** (`OCP FP8 + FP8KV`) | **49.1 / 48.2 tok/s** (`S=512 / 2048`) | **2.07x** (`S=512`) / avoids Eager OOM (`S=2048`) | Verified (`9.05–9.45 GB` VRAM) |
| **RX 9070 XT (`gfx1201`) Qwen2.5-14B-Instruct-AWQ** (`W4A16`) | **10.35 GB Peak VRAM** (16 GB card) | Fits & generates on 16 GB VRAM | Verified |
| **MI300X (`gfx942`) Skinny-M FP8 MFMA Linear** (`M=1..16`, `W_qkv`/`W_o`) | **7.9 – 11.2 µs** | **1.74x – 2.52x** vs. `torch._scaled_mm` (`hipBLASLt`) | Verified (`0.000`–`0.250` ULP) |
| **MI300X (`gfx942`) 32-Layer PagedAttention Decode** (`block_size=16, varlen`) | **0.96 / 0.93 ms** (`B=1, BF16 / FP8`) | **15.85x / 16.37x** (`B=1`), **11.11x / 11.85x** (`B=8`, `3.82 / 3.58 ms`) vs. SDPA | Exact (`max_diff <= 1.95e-3`) |
| **MI300X (`gfx942`) FlashAttention-2 Forward** (`FP8 / BF16`, `S=8192`) | **651.4 / 411.6 TFLOPS** | **1.69x – 1.85x** (FP8) / **1.19x – 1.36x** (BF16) vs. SDPA | Exact (`0` mismatches) |
| **MI300X (`gfx942`) INT8 GEMM TN** (`I8 -> FP32/I32/BF16`) | **1,472.2 / 1,128.9 TOPS** | — | Exact (`0 / 16,777,216` mismatches) |
| **MI300X (`gfx942`) FP8 GEMM TN** (`init-const`, `0x3c`) | **1,513.8 TFLOPS** | **90.8% – 102.0%** vs. `hipBLASLt` (Best of 256, >=4K) | Exact (`0 / 67,108,864` mismatches) |
| **MI300X (`gfx942`) FP8 GEMM TN** (`init-random`, `E4M3FNUZ`) | **1,130.0 TFLOPS** | **97.4% – 104.9%** vs. `hipBLASLt` (Best of 256, >=4K) | Exact (`0 / 67,108,864` mismatches) |
| **MI300X (`gfx942`) BF8 & Mixed FP8/BF8** (`8192^3`) | **1,457.2 / 1,142.7 TFLOPS** | — | Exact (`0 / 67,108,864` mismatches) |
| **MI300X (`gfx942`) HGEMM TN** (`init-random`, FP16 `[-1, 1]`) | **605.1 TFLOPS** | **101.0% – 102.9%** vs. `hipBLASLt` | Exact (`0 / 67,108,864` mismatches) |
| **MI300X (`gfx942`) HGEMM TN** (`init-const`, `0x3c`) | **798.4 TFLOPS** | **97.5% – 100.8%** vs. `hipBLASLt` | Exact (`0 / 67,108,864` mismatches) |
| **MI300X (`gfx942`) BF16 GEMM TN** (`init-const` / `init-random`) | **792.7 / 571.8 TFLOPS** | — | Exact (`0 / 67,108,864` mismatches) |
| **MI300X (`gfx942`) TF32 (`XF32`) GEMM TN** (`8192^3`) | **342.9 / 267.3 TFLOPS** | — | Exact (`0 / 16,777,216` mismatches) |
| **MI300X (`gfx942`) Fused Epilogue** (`ReLU` / `GELU` / `SiLU`) | **795.2 / 795.1 / 793.6 TFLOPS** | **+0.35% – +1.14%** fusion overhead | Exact (`0 / 67,108,864` mismatches) |
| **MI210 (`gfx90a`) SGEMM** (`NN / NT / TN / TT`, 4K) | **34.74 TFLOPS** | **100.7% – 103.4%** vs. `rocBLAS` | Exact Match |


## Radeon RX 9070 XT (`gfx1201`)

The RDNA 4 inference path uses native Wave32 assembly for selected prefill shapes
and HIP kernels for OCP E4M3 FP8, split-KV decoding, and shape-selected skinny WMMA.
The MI300X measurements above use CDNA assembly and FNUZ FP8.

| RX 9070 XT workload | Prompt | PyTorch BF16 Eager | Optimized OCP FP8 weights and KV | Peak allocated VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 512 | 27.7 tok/s | 65.5 tok/s | 8.42 GB |
| Qwen2.5-7B-Instruct | 2048 | 25.6 tok/s | 64.6 tok/s | 8.84 GB |
| Qwen3-8B | 512 | 23.7 tok/s | 49.1 tok/s | 9.05 GB |
| Qwen3-8B | 2048 | OOM | 48.2 tok/s | 9.45 GB |

Measured with ROCm 7.2.4 and PyTorch 2.9.1, batch 1 and 128 generated tokens.
These are steady-state decode rates with CPU-packed FP8 weights. Contexts and
quantization settings differ from the MI300X figures.

For the 16 GB Radeon card, `load_awq_model` loads asymmetric INT4 AWQ GEMM
safetensors directly. Decode uses a fused W4A16 kernel. Prefill dequantizes one
projection at a time and calls PyTorch linear. Qwen2.5-14B-Instruct-AWQ peaked at
**10.35 GB** while loading and generating on the RX 9070 XT.

```python
import torch
from transformers import AutoTokenizer
from pytorch_ext.w4a16 import load_awq_model

model_id = "Qwen/Qwen2.5-14B-Instruct-AWQ"
model = load_awq_model(model_id, dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_id)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is the capital of Taiwan?"}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tokenizer.decode(output[0, inputs.input_ids.size(1):], skip_special_tokens=True))
```

Reproduce the Radeon measurements with
[`bench_gfx1201_inference.py`](benchmarks/bench_gfx1201_inference.py) and
[`check_gfx1201_awq.py`](benchmarks/check_gfx1201_awq.py).

Use `optimized.generate(..., use_decode_graph=True)` to capture single-token
decode for an unpadded batch. On gfx1201, full-model graph replay was verified
through 128 generated tokens with both Qwen checkpoints.

### Native Wave32 assembly

`generator.gfx12_gemm.Gfx12Gemm` emits BF16 and OCP E4M3 FP8 TN kernels for
contiguous `A[M,K]` and `B[N,K]`, with FP32 output by default. The FP8
epilogue also writes BF16 directly with `out_dtype=torch.bfloat16`. Activation
and weight scales may independently be scalars or vectors of length `M` and
`N` respectively. `pytorch_ext.gfx12_asm.asm_gemm` compiles and runs the
kernel. The cooperative FP8 kernel supports any positive `M` with `N` and
`K` divisible by 64, within 32-bit byte indexing limits. Each target,
`(N, K, tile)`, scale mode, and output dtype shares a code object across
row counts. The last tile zero-fills invalid A rows and masks the scale reads
and output writes. BF16 and the narrow FP8 kernel use their own tile alignment
for all three dimensions.
For aligned BF16 shapes, four waves share padded, double-buffered LDS tiles.
The `4096³` case uses a `128×128×32` tile. The two `N=4608, K=3584`
shapes below use a `128×96×64` tile with one LDS buffer. At `M=2048`, each
group of four M tiles reuses the same B rows before advancing to the next N tile.

| RX 9070 XT GEMM | Native ASM | PyTorch | Cosine similarity |
| :--- | ---: | ---: | ---: |
| BF16 TN, `4096³` | 107.07 TFLOPS | 89.23 TFLOPS | >0.99999 |
| BF16 TN, `2048×4608×3584` | 126.51 TFLOPS | 124.36 TFLOPS | >0.99999 |
| BF16 TN, `512×4608×3584` | 121.49 TFLOPS | 105.63 TFLOPS | >0.99999 |
| OCP FP8 TN, `4096³`, scalar scale, BF16 output | 212.63 TFLOPS | 219.27 TFLOPS | >0.99999 |
| OCP FP8 TN, `4096³`, row/channel scale, BF16 output | 203.82 TFLOPS | 155.46 TFLOPS | >0.99999 |

For the two `N=4608, K=3584` rows, timings are medians of seven trials with
alternating measurement order. Native GEMM returns FP32 and PyTorch matmul
returns BF16. The native maximum absolute error against FP32 matmul was
`5.15e-5` across these two shapes.

The OCP FP8 kernel shares 16-byte-padded LDS tiles across four waves and
loads each packed WMMA input with one LDS b64 instruction. The
`128×128×128` single-buffer schedule won the square and prefill sweeps. It
reorders full groups of four M tiles for L2 reuse. A two-buffer schedule
is used for smaller aligned K tiles. On RX 9070 XT, row/channel-scaled BF16
output dispatches to assembly for `M >= 512` and `N, K` between 3072 and
32768, with both divisible by 128. The smaller tile for `N` divisible by 64
alone stays on PyTorch scaled MM in the prefill path. Peak measured
FP32-output throughput was 226.88 TFLOPS.

| BF16-output projection (M×N×K) | Native ASM µs / TFLOPS | PyTorch scaled MM µs / TFLOPS |
| :--- | ---: | ---: |
| `128×4608×3584` | 45.3 / 93.39 | 54.2 / 78.02 |
| `256×4608×3584` | 57.9 / 146.01 | 59.9 / 141.22 |
| `512×4608×3584` | 85.8 / 197.04 | 113.1 / 149.51 |
| `513×4608×3584` | 107.5 / 157.69 | 137.9 / 122.88 |
| `1024×4608×3584` | 159.4 / 212.22 | 198.5 / 170.42 |
| `1500×4608×3584` | 244.5 / 202.68 | 293.8 / 168.66 |
| `2048×4608×3584` | 314.2 / 215.28 | 410.7 / 164.72 |
| `4096×4608×3584` | 677.7 / 199.65 | 835.5 / 161.93 |
| `2048×6144×4096` | 488.2 / 211.16 | 733.2 / 140.59 |
| `2048×4096×12288` | 923.1 / 223.34 | 1534.8 / 134.32 |

Run `bench_gfx1201_asm_gemm.py` for the 80-case row/channel-scaled BF16
comparison with seven alternating trials per shape. All cases were finite,
with minimum cosine similarity of `0.99999988` against scaled MM and
`0.99999851` against sampled FP32 matmul including the final row.
The 54 cases that met the dispatch rule were 1.03–1.72× as fast as scaled MM.
An additional 20 cases with dimensions around the lower dispatch limit
also favored assembly and met the same accuracy thresholds.

With OCP FP8 weights and KV and batch 1, the table shows warm prefill TTFT
with the assembly projection dispatch disabled → enabled. Both paths
use the same attention kernels and generate 64 tokens. The numbers are medians
of three alternating trials. Decode throughput varied by less than 0.1%.

| Prompt tokens | Qwen2.5-7B-Instruct TTFT (ms) | Qwen3-8B TTFT (ms) |
| ---: | ---: | ---: |
| 512 | 53.2 → 49.7 | 65.0 → 53.5 |
| 1024 | 106.2 → 98.8 | 126.2 → 103.5 |
| 1500 | 175.8 → 155.5 | 201.7 → 163.4 |
| 2048 | 217.3 → 201.9 | 261.5 → 209.5 |
| 4096 | 481.4 → 451.0 | 576.7 → 489.1 |

Reproduce with
`bench_gfx1201_inference.py decode --lengths 512 1024 1500 2048 4096 --gen-len 64 --fp8-kv --graph-mode eager --compare-asm-fp8`.

Native BF16 FA2 supports head dimensions 64 and 128, causal offsets, GQA, sliding
windows, softcap, and a custom scale. `pytorch_ext.gfx12_fa2.asm_flash_attention`
returns FP32 for reference comparisons. `pytorch_ext.flash_attention` returns
BF16. In optimized models, batch-one square causal GQA prefill uses the native
kernel from 2048 tokens for the measured 28/4 or 32/8 Q/KV head configurations
with head dimension 128, and for 32/8 with head dimension 64. Other standard
prefill shapes use PyTorch SDPA. The earlier HIP experiment remains available
through `amdgpu_arch.wmma_flash_attention`.

| RX 9070 XT BF16 causal FA2 | Tokens | Native ASM | PyTorch SDPA | Native TFLOPS |
| :--- | ---: | ---: | ---: | ---: |
| 28/4 heads, D=128 | 2048 | 0.97 ms | 1.52 ms | 31.05 |
| 28/4 heads, D=128 | 4096 | 3.65 ms | 5.04 ms | 32.92 |
| 32/8 heads, D=128 | 2048 | 1.12 ms | 1.73 ms | 30.70 |
| 32/8 heads, D=128 | 4096 | 4.15 ms | 5.79 ms | 33.09 |
| 32/8 heads, D=64 | 2048 | 0.95 ms | 1.02 ms | 18.07 |
| 32/8 heads, D=64 | 4096 | 3.28 ms | 3.53 ms | 20.93 |

The unscaled BF16 kernel benchmarks had maximum absolute error of `7.4e-6`
against PyTorch FP32. An outlier sample from the final Qwen2.5 layer with FP8
weights and KV reached `1.11e-2` against an explicit FP32 matmul/softmax
reference.

With 2048-token prompts and OCP FP8 weights and KV, warm prefill TTFT was
211.7 ms versus 224.8 ms for Qwen2.5-7B-Instruct and 255.4 ms versus
273.5 ms for Qwen3-8B.
Reproduce with [the GEMM benchmark](benchmarks/bench_gfx1201_asm_gemm.py) and
[the FA2 benchmark](benchmarks/bench_gfx1201_asm_fa2.py).

---

## Quickstart: Drop-In LLM Acceleration (1 Line of Code)

### 1. Install & Verify Environment
```bash
pip install -e . --no-build-isolation
amdgpu-arch-doctor   # or: python3 -m amdgpu_arch.doctor
```

### 2. Supported Model Families
| Model Family | Integration Mode | Key Fused Primitives | Verified Status (MI300X & RX 9070 XT) |
| :--- | :---: | :--- | :--- |
| **Llama 2 / 3 / 3.1 / 3.2 / 3.3** | Full Fusion (`optimize`) | RMSNorm, QKV, RoPE+KV, FA2/FD, SwiGLU, Skinny-MFMA | **MI300X**: `83/83` greedy match, `191.6 tok/s` (`B=1`) / `1,095 tok/s` (`B=8`) |
| **Qwen2 / Qwen2.5** (`7B–72B`, `14B-AWQ`) | Full Fusion (`optimize` / `load_awq_model`) | Fused `qkv_bias` inside `fused_rope_kv_write`, GQA, optional SWA, W4A16 | **MI300X**: `Qwen2.5-7B` `32/32` match (`175.2 tok/s`); **RX 9070 XT**: `7B` `65.5 tok/s` (`2.36x`), `14B-AWQ` `10.35 GB` |
| **Qwen3 Dense** (`0.6B–32B`) | Full Fusion (`optimize`) | Fused per-head `QK-Norm` + RoPE + KV-Write, explicit `head_dim` | **MI300X**: `Qwen3-8B` `32/32` match (`1.64x` Prefill); **RX 9070 XT**: `Qwen3-8B` `49.1 tok/s` (`2.07x`) |
| **Mistral** (`SWA`) | Full Fusion (`optimize`) | `window_size` FA2/FD + chunked prefill `causal_offset` | `sliding_window=64`: `cos=0.99997` (Prefill & Decode) |
| **Gemma-2 / Gemma-3 Dense** | Full Fusion (`optimize`) | `head_dim=256`, `(1+w)` RMSNorm, `GeGLU`, `tanh` `softcap`, 4-norm sandwich, dual RoPE | `Gemma2` `cos=0.99995+` / `Gemma3` `cos=0.99994+` (BF16), `0.994` (FP8) |
| **MoE & Other PyTorch Models** | Attention-only (`sdpa_kernel` / `attn_implementation`) | Auto-routes `head_dim ∈ {64, 128, 256}` SDPA to FA2/FD; safe fallback otherwise | Automatic fallback on unsupported masks/dtypes/training |

### 3. Three Ways to Plug Into Your Model

#### Option A (Recommended): One-Line Full-Stack Optimization (`amdgpu_arch.optimize`)
Works out of the box with HuggingFace `transformers` `.forward()` and `.generate()`, including **left-padded batched prompts** (`attention_mask`):
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import amdgpu_arch

model_id = "Qwen/Qwen3-8B"  # Also works for Llama-3, Qwen2.5, Mistral, Gemma-2, Gemma-3
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="cuda"
).eval()

# 1-line drop-in:
#   amdgpu_arch.optimize(model)                        -> Lossless BF16 full fusion
#   amdgpu_arch.optimize(model, fp8=True)              -> FP8 W8A8 + Skinny-MFMA (gfx942) / Skinny-WMMA (gfx1201)
#   amdgpu_arch.optimize(model, fp8=True, fp8_kv=True) -> Full FP8 weights + FP8 KV cache
model = amdgpu_arch.optimize(model, fp8=True)

prompts = ["Explain FlashAttention-2 briefly:", "What is HBM3 bandwidth on MI300X?"]
inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tokenizer.batch_decode(out, skip_special_tokens=True))
```
> If `model` uses an unsupported architecture (e.g., MoE) or runs on an unsupported device, `amdgpu_arch.optimize(model)` automatically falls back to `attn_implementation="amdgpu_arch"` (or native PyTorch attention) without raising an error.

#### Option B: HuggingFace Attention-Only Drop-In (`attn_implementation="amdgpu_arch"`)
Importing `amdgpu_arch` automatically registers `"amdgpu_arch"` in HuggingFace `ALL_ATTENTION_FUNCTIONS` (safe for MoE or custom models):
```python
import torch
from transformers import AutoModelForCausalLM
import amdgpu_arch  # registers "amdgpu_arch" attention backend

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-30B-A3B",
    dtype=torch.bfloat16,
    device_map="cuda",
    attn_implementation="amdgpu_arch",
)
```

#### Option C: Pure PyTorch SDPA Context Manager & Low-Level Ops
```python
import amdgpu_arch

# Intercept F.scaled_dot_product_attention inside any PyTorch module:
with amdgpu_arch.sdpa_kernel():
    out = any_pytorch_model(x)

# Or call custom ops directly (supports window_size, causal_offset, softcap, scale, varlen):
out = amdgpu_arch.flash_attention(q, k, v, causal=True, window_size=4096, softcap=50.0)
out_var = amdgpu_arch.flash_attention_varlen(q_packed, k_packed, v_packed, cu_q, cu_k, causal=True)
```

---

## Key Capabilities

1. **Full CDNA 3 Multi-Precision DSL & Bundling**: Express **INT8**, **FP8 (`E4M3FNUZ`)**, **BF8 (`E5M2FNUZ`)**, **mixed FP8/BF8**, **BF16**, **FP16**, **TF32 (`XF32`)**, and **FP32** GEMM kernels cleanly via `GemmKernel`, and compile multiple macro-tiles into a single Code Object (`.co`) and TOML catalog (`.toml`) in one `clang++` invocation via `GemmKernelBundle`.
2. **Fused Epilogue (`ReLU`, `SiLU`, `GELU`) & FP16/BF16 Output Packing**: Fuse element-wise activations (with 4-wide transcendental interleaving to eliminate CDNA 3 `VALUTransUseHazard` stalls), per-tensor `alpha` dequantization (`INT8 -> FP32/BF16`, `FP8 -> FP16/BF16`), and in-place `v_cvt_pkrtz_f16_f32` / RNE `v_perm_b32` output packing (`buffer_store_dwordx2`) with **0 extra VGPRs**.
3. **Arbitrary Shape & Parallelism Support (Edge/Tail, Split-K & Stream-K)**:
   - **Edge Tile Shifting & Vectorized K-Tail**: Boundary workgroups shift their tile coordinates (`m - BM`, `n - BN`) to reuse wide vectorized global loads (`buffer_load_dwordx4`) with epilogue bounds-masking, paired with a hoisted, sub-index batched `tail_k` loop for arbitrary `M, N, K >= 1`.
   - **Two-Pass Split-K (GSU) & Single-Pass Stream-K**: Supports global K-splitting (`--split-k`) and a Single-Pass **Two-Tile DP+SK Hybrid** Stream-K (`--stream-k`) with a 6-deep ring-buffer fused epilogue reduction.
4. **Two-Tier Mode-Aware `Size -> Kernel` Auto-Selection (`KernelSelector` & `--auto`)**: Combines a mode-aware `[dispatch]` lookup table (`<kernel>`, `<kernel>|sk`, `<kernel>|gsu=<G>`) in TOML with an analytical CU-utilization and tile-efficiency heuristic for unseen matrix dimensions (see [`tuner/hgemm_mi300x_autotune.py`](tuner/hgemm_mi300x_autotune.py)).
5. **Zero-GPU GCN Virtual Machine Simulator**: Emulates AMDGCN instructions, VGPR/SGPR/AccVGPR state, and LDS/VMEM memory models in pure Python—catching register and data-hazard bugs before hardware runs.
6. **High-Throughput C++ / HIP Runner**: In-process batch benchmarking (`--all`), automatic kernel & parallelism selection (`--auto`), per-tensor `--alpha` scaling, and hardware validation (`GeneratorRunner`).

```mermaid
graph LR
    DSL["GemmKernel / Attention Codegen (GEMM + FA2 + FlashDecoding)"] -->|"AST & Scheduler"| GEN["AMDGPU Codegen (DP / Split-K / Stream-K / FP8-KV)"]
    GEN -->|"Instructions"| VM["Python GCN VM Simulator (284 Tests)"]
    GEN -->|"Single-Pass clang++"| CO["Code Object (.co) + TOML"]
    CO -->|"C++ TORCH_LIBRARY / torch.compile"| PT["PyTorch & Llama-3-8B (Eager / HIP Graph)"]
    CO -->|"--auto / KernelSelector"| RUN["GeneratorRunner (HIP)"]
    PT -->|"Launch"| GPU["AMD Instinct GPU (gfx90a / gfx942)"]
    RUN -->|"Launch"| GPU
```

---

## LLM Attention & Real Llama-3-8B End-to-End Benchmarks (`MI300X`)

Evaluated end-to-end on **AMD Instinct MI300X (`gfx942`)** inside PyTorch `2.9.1+rocm7.2.4` using **`NousResearch/Meta-Llama-3-8B-Instruct` (`BF16`, 32 layers)** against PyTorch's default **`F.scaled_dot_product_attention` (`AOTriton` backend)**.

![MI300X Meta-Llama-3-8B End-to-End Decode Performance](docs/assets/mi300x_llama3_decode.svg)

### Full-Stack Llama-3-8B & PagedAttention Highlights
- **Lossless BF16 `FusedLlamaModel` (`160.1 tok/s` `B=1`, `924.4 tok/s` `B=8`)**: Fuses `RMSNorm + Residual`, packed `W_qkv` / `W_gate_up`, `SwiGLU`, and `RoPE + StaticCache Write` in [fused_llama_kernels.hip](pytorch_ext/csrc/fused_llama_kernels.hip) alongside our double-buffered GQA-4 Split-KV FlashDecoding—crushing HuggingFace SDPA by **3.55x–4.39x** (`83/83` exact greedy token match).
- **Full-Stack FP8 `W8A8 + FP8 KV` & Skinny-M / Split-K MFMA (`191.6 tok/s` `B=1`, `1,095.0 tok/s` `B=8`, `39,816 tok/s` Prefill)**: Fuses `RMSNorm / SwiGLU + Dynamic FP8 Quant` in FP32 registers, replaces `_scaled_mm` with custom Skinny-M (`7.9–11.2 µs`, **1.74x–2.52x**) and `Split-K=4 + Reduce+Norm+Quant` (`1.43x`) MFMA kernels plus FP8 `lm_head` (`1.78x`), achieving **5.28x** (`B=1, 8K` Decode) and **1.71x–1.72x** (Prefill) over HuggingFace SDPA.
- **Serving-Ready Double-Buffered GQA-4 PagedAttention (`0.93 ms` `B=1`, `3.58 ms` `B=8` at `8K`)**: `pytorch_ext.flash_decoding_paged` combines adaptive GQA-4 packing (4x less KV traffic for `B >= 2`) and 2-stage software-pipelined KV prefetch for `[num_blocks, H_kv, 16, D]` paged KV pools, `varlen seq_lens`, `block_table`, and `torch.compile(fullgraph=True)` (**16.37x** `B=1`, **11.85x** `B=8` vs. SDPA).
- **4-Deep LDS Ring & `s_setprio` FA2 Prefill (`375.0 TFLOPS` BF16 / `517.5 TFLOPS` FP8)**: 4-deep `ds_read_b64` prefetch ring (`lgkmcnt=3`) + `s_setprio(1/0)` MFMA priority scheduling + `128x64` BF16 tile (**1.19x–1.36x** BF16, **1.69x–1.85x** FP8 vs. SDPA).

![MI300X FlashAttention-2 and FlashDecoding Suite](docs/assets/mi300x_attention_suite.svg)

| Llama-3-8B Workload (`32 Layers`) | Mode | PyTorch HF SDPA (`AOTriton`) | `FusedLlamaModel` (`BF16`) | `FusedLlamaModel` (`FP8 W8A8 + FP8 KV`) | End-to-End Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Prefill** (`B=1, S=2048`) | Eager | `92.01 ms` | `74.15 ms` (`27,619 tok/s`) | **`53.63 ms` (`38,185 tok/s`)** | **1.24x** / **1.72x** |
| **Prefill** (`B=1, S=4096`) | Eager | `175.74 ms` | `147.28 ms` (`27,810 tok/s`) | **`102.87 ms` (`39,816 tok/s`)** | **1.19x** / **1.71x** |
| **Decode** (`B=1, S_kv=4096`) | Eager | `22.17 ms` (`45.1 tok/s`) | `6.25 ms` (`160.1 tok/s`) | **`5.24 ms` (`190.9 tok/s`)** | **3.55x** / **4.23x** |
| **Decode** (`B=1, S_kv=8192`) | Eager | `29.65 ms` (`33.7 tok/s`) | `6.75 ms` (`148.1 tok/s`) | **`5.71 ms` (`175.1 tok/s`)** | **4.39x** / **5.19x** |
| **Decode** (`B=8, S_kv=4096`) | Eager | `21.57 ms` (`370.9 tok/s`) | `9.00 ms` (`888.8 tok/s`) | **`7.37 ms` (`1,085.6 tok/s`)** | **2.40x** / **2.93x** |
| **Decode** (`B=1, S_kv=4096`) | **HIP Graph** | `21.22 ms` (`47.1 tok/s`) | `6.41 ms` (`155.9 tok/s`) | **`5.22 ms` (`191.6 tok/s`)** | **3.31x** / **4.07x** |
| **Decode** (`B=1, S_kv=8192`) | **HIP Graph** | `30.17 ms` (`33.1 tok/s`) | `7.02 ms` (`142.4 tok/s`) | **`5.71 ms` (`175.1 tok/s`)** | **4.30x** / **5.28x** |
| **Decode** (`B=8, S_kv=4096`) | **HIP Graph** | `21.22 ms` (`377.0 tok/s`) | `8.92 ms` (`896.4 tok/s`) | **`7.35 ms` (`1,087.7 tok/s`)** | **2.38x** / **2.89x** |
| **Decode** (`B=8, S_kv=8192`) | **HIP Graph** | `30.69 ms` (`260.7 tok/s`) | `11.42 ms` (`700.6 tok/s`) | **`9.58 ms` (`835.4 tok/s`)** | **2.69x** / **3.20x** |
| **PagedAttention Decode** (`B=1, S_kv=8192`, 32L) | `block_table` | `15.22 ms` | `0.96 ms` (`BF16 Paged`) | **`0.93 ms` (`FP8 Paged`)** | **15.85x** / **16.37x** |
| **PagedAttention Decode** (`B=8, S_kv=8192`, 32L) | `block_table` | `42.43 ms` | `3.82 ms` (`BF16 Paged`) | **`3.58 ms` (`FP8 Paged`)** | **11.11x** / **11.85x** |

---

## Performance Benchmarks — AMD Instinct MI300X (`gfx942`) FP8, BF16 & Fused Epilogue

![MI300X Multi-Precision GEMM Peak Throughput](docs/assets/mi300x_gemm_overview.svg)

### 1. FP8 (`E4M3FNUZ`) Multi-Size Comparison vs. `hipBLASLt` (Best of 256)

Evaluated on **AMD Instinct MI300X** (`v_mfma_f32_16x16x32_fp8_fp8`, `TN`, FP8 inputs, FP32 accumulation) against **`hipBLASLt` (Best of 256 heuristic solutions)** using a 3-tile bundle (`256x224x128`, `256x128x128`, `128x128x128`) with `dtva_pgr2` and zero-conflict `VWB=2` LDS layout.

```
init-random (Real FP8 E4M3FNUZ [-1, 1] Workload) — Throughput (TFLOPS)
  8192x8192x8192  | Ours:      [███████████████████████████████▏    ] 1130.0 TFLOPS (104.9%)
                  | hipBLASLt: [█████████████████████████████▋      ] 1077.3 TFLOPS
  4096x4096x14336 | Ours:      [███████████████████████████████▏    ] 1127.7 TFLOPS (98.6%)
                  | hipBLASLt: [███████████████████████████████▌    ] 1143.7 TFLOPS
  4096x8192x8192  | Ours:      [██████████████████████████████▍     ] 1106.4 TFLOPS (97.4%)
                  | hipBLASLt: [███████████████████████████████▎    ] 1135.8 TFLOPS

init-const (0x3c Constant Fill) — Throughput (TFLOPS)
  4096x4096x14336 | Ours:      [██████████████████████████████████▏  ] 1513.8 TFLOPS (97.7%)
                  | hipBLASLt: [███████████████████████████████████  ] 1548.8 TFLOPS
  8192x8192x8192  | Ours:      [█████████████████████████████████▍  ] 1444.4 TFLOPS (102.0%)
                  | hipBLASLt: [████████████████████████████████▋   ] 1416.0 TFLOPS
```

| Matrix Size (`M x N x K`) | Best Bundle Tile | `init-const` Ours / `hipBLASLt` (TFLOPS) | `% of hipBLASLt` | `init-random` Ours / `hipBLASLt` (TFLOPS) | `% of hipBLASLt` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `8192 x 8192 x 8192` | `256x224x128` (`wgm2_xcc8`) | **1,444.4** / 1,416.0 | **102.0%** | **1,130.0** / 1,077.3 | **104.9%** |
| `4096 x 8192 x 8192` | `256x224x128` (`wgm1` / `wgm2`) | 1,426.9 / 1,539.5 | 92.7% | 1,106.4 / 1,135.8 | **97.4%** |
| `8192 x 4096 x 8192` | `256x224x128` (`wgm1_xcc1`) | 1,430.6 / 1,498.9 | 95.4% | 1,103.1 / 1,104.4 | **99.9%** |
| `4096 x 4096 x 14336` | `256x224x128` (`wgm1` / `wgm2`) | 1,513.8 / 1,548.8 | **97.7%** | 1,127.7 / 1,143.7 | **98.6%** |
| `4096 x 4096 x 4096` | `256x224x128` (`wgm1_xcc1`) | 1,239.4 / 1,365.0 | 90.8% | **1,036.3** / 1,003.5 | **103.3%** |
| `8192 x 2432 x 8192` | `256x128x128` (`wgm1_xcc1`) | 1,148.6 / 1,429.3 | 80.4% | 923.9 / 1,048.9 | 88.1% |
| `2048 x 2048 x 2048` | `128x128x128` (`wgm2_xcc8`) | 748.3 / 963.2 | 77.7% | 642.7 / 701.9 | 91.6% |

### 2. Full CDNA 3 Datatype Matrix, Output Epilogues & Fused Activations (`8192 x 8192 x 8192`, `256x224`)

| Workload (`A x B -> D`) | Tile / Atom | `init-const` (ms / TFLOPS) | `init-random` (ms / TFLOPS) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`INT8 -> FP32`** (`--alpha` dequant) | `256x224x128` / `16x16x32_i8` | 0.7469 ms / **1,472.2** | 0.9739 ms / **1,128.9** | `v_cvt_f32_i32` + alpha scale |
| **`INT8 -> INT32`** | `256x224x128` / `16x16x32_i8` | 0.7483 ms / **1,469.4** | 0.9826 ms / **1,118.9** | Direct INT32 store |
| **`INT8 -> BF16`** (`--alpha` dequant) | `256x224x128` / `16x16x32_i8` | 0.7497 ms / **1,466.6** | 0.9959 ms / **1,104.0** | `v_cvt_f32_i32` + RNE BF16 pack |
| **`BF8 x FP8 -> FP32`** | `256x224x128` / `16x16x32_bf8_fp8` | 0.7545 ms / **1,457.2** | 0.9622 ms / **1,142.7** | Mixed 8-bit MFMA |
| **`BF8 x BF8 -> FP32`** | `256x224x128` / `16x16x32_bf8_bf8` | 0.7559 ms / **1,454.5** | 0.9638 ms / **1,140.8** | `E5M2FNUZ` |
| **`FP8 x BF8 -> FP32`** | `256x224x128` / `16x16x32_fp8_bf8` | 0.7572 ms / **1,452.0** | 0.9687 ms / **1,135.1** | Mixed 8-bit MFMA |
| **`FP8 -> FP16`** | `256x224x128` / `16x16x32_fp8_fp8` | 0.7568 ms / **1,452.8** | 0.9766 ms / **1,125.9** | `v_cvt_pkrtz_f16_f32` (`dwordx2`) |
| **`FP8 -> BF16`** | `256x224x128` / `16x16x32_fp8_fp8` | 0.7582 ms / **1,450.1** | 0.9728 ms / **1,130.2** | RNE `v_perm_b32` (`dwordx2`) |
| **`FP8 -> BF16 + SiLU`** | `256x224x128` / `16x16x32_fp8_fp8` | 0.7630 ms / **1,441.1** | 0.9861 ms / **1,115.0** | Fused `SiLU` + 2B BF16 store |
| **`FP16 -> FP32`** (`none`) | `256x224x64` / `16x16x16f16` | 1.377 ms / **798.6** | 1.822 ms / **603.3** | Baseline HGEMM |
| **`FP16 -> FP32 + ReLU / GELU / SiLU`** | `256x224x64` / `16x16x16f16` | **795.2 / 795.1 / 793.6** | **601.3 / 598.7 / 596.5** | +0.35% – +1.14% fusion overhead |
| **`BF16 -> FP32`** | `256x224x64` / `16x16x16bf16_1k` | 1.387 ms / **792.7** | 1.923 ms / **571.8** | BGEMM |
| **`TF32 (XF32) -> FP32`** | `256x224x32` / `16x16x8_xf32` | 3.207 ms / **342.9** | 4.113 ms / **267.3** | CDNA 3 `XF32` |

---

## Performance Benchmarks — AMD Instinct MI300X (`gfx942`) HGEMM

Evaluated on **AMD Instinct MI300X** (CDNA 3 `gfx942`, 304 Compute Units, TN layout, FP16 inputs, FP32 accumulation) against **AMD `hipBLASLt`** using a 3-tile golden bundle (`256x224x64`, `256x128x64`, `128x128x64`) with `--auto` selection.

### Core Optimization Highlights
- **DTVA + PGR2 Double-Stage Prefetching**: Streams Matrix A directly into VGPRs (`direct_to_vgpr_a`) while staging Matrix B through double-buffered LDS with a single `s_barrier` per K-tile.
- **Zero-Conflict Vectorized LDS (`VWB=2`)**: Interleaved N-tiling (`lds_block_size_per_pad_b=256`, `lds_pad_b=16`) eliminates all `ds_read_b128` bank conflicts on CDNA 3.
- **Row-Paired A-Load & Pipelined Epilogue**: Aligns global A-loads with compute sub-iterations to cut redundant L2 traffic and double-buffers `beta == 0` epilogue stores using dead K-loop VGPRs (`0` extra VGPRs).
- **Analytical Tile Auto-Selection (`--auto`)**: Dynamically switches between `256x224x64`, `256x128x64`, and `128x128x64` to eliminate tail-wave CU underutilization on smaller or narrow shapes.

### Throughput at a Glance (Large Matrices)

```
init-random (Real FP16 [-1, 1] Workload) — Throughput (TFLOPS)
  8192x8192x8192  | Ours:      [███████████████████████████████     ] 603.1 TFLOPS  (101.0%)
                  | hipBLASLt: [██████████████████████████████▋     ] 597.4 TFLOPS
  4096x8192x8192  | Ours:      [███████████████████████████████     ] 604.3 TFLOPS  (102.9%)
                  | hipBLASLt: [██████████████████████████████▏     ] 587.5 TFLOPS
  4096x4096x14336 | Ours:      [██████████████████████████████▋     ] 596.2 TFLOPS  (100.5%)
                  | hipBLASLt: [██████████████████████████████▌     ] 593.5 TFLOPS

init-const (0x3c Constant Fill) — Throughput (TFLOPS)
  8192x8192x8192  | Ours:      [█████████████████████████████████▋  ] 797.9 TFLOPS  (97.4%)
                  | hipBLASLt: [██████████████████████████████████▌ ] 819.2 TFLOPS
  8192x4096x8192  | Ours:      [█████████████████████████████████▏  ] 785.2 TFLOPS  (100.8%)
                  | hipBLASLt: [████████████████████████████████▉   ] 778.9 TFLOPS
```

### Multi-Size Comparison (`--auto` 3-Tile Bundle vs. `hipBLASLt`)

| Matrix Size (`M x N x K`) | Auto-Selected Tile | `init-const` Ours / `hipBLASLt` (TFLOPS) | `% of hipBLASLt` | `init-random` Ours / `hipBLASLt` (TFLOPS) | `% of hipBLASLt` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `8192 x 8192 x 8192` | `256x224x64` (`wgm1_xcc1`) | 797.9 / 819.2 | **97.4%** | **603.1** / 597.4 | **101.0%** |
| `4096 x 8192 x 8192` | `256x224x64` (`wgm2_xcc8`) | 793.6 / 803.7 | **98.7%** | **604.3** / 587.5 | **102.9%** |
| `8192 x 4096 x 8192` | `256x224x64` (`wgm2_xcc8`) | **785.2** / 778.9 | **100.8%** | 582.8 / 585.8 | **99.5%** |
| `4096 x 4096 x 14336` | `256x224x64` (`wgm2_xcc8`) | 777.0 / 816.4 | **95.2%** | **596.2** / 593.5 | **100.5%** |
| `4096 x 4096 x 4096` | `256x224x64` (`wgm2_xcc8`) | 659.9 / 774.4 | 85.2% | 536.2 / 565.9 | **94.8%** |
| `8192 x 2432 x 8192` | `256x128x64` (`wgm2_xcc8`) | 606.8 / 785.6 | 77.2% | 481.0 / 584.4 | 82.3% |
| `2048 x 2048 x 2048` | `128x128x64` (`wgm2_xcc8`) | 344.2 / 485.3 | 70.9% | 289.0 / 397.4 | 72.7% |

> **Hardware Efficiency (`8192 x 8192 x 8192`, `rocprofv3`)**:
> | Metric | Ours (`256x224x64`) | `hipBLASLt` Champion | Delta |
> | :--- | :---: | :---: | :---: |
> | **LDS Bank Conflicts** | **0** | 14,435,328 | **-100%** |
> | **LDS Issue Stall (`SQ_WAIT_INST_LDS`)** | **1,194,216** | 15,952,293 | **-92.5%** |
> | **HBM Read Requests (`TCC_EA0_RDREQ`)** | **13,998,744** | 16,151,458 | **-13.3%** |
> | **Wait Cycles (`SQ_WAIT_ANY`)** | **52,044,734** | 61,243,860 | **-15.0%** |

### Edge / Tail, Split-K & Stream-K Benchmarks (Auto-Tuned 6-Kernel Bundle vs. `hipBLASLt` Best of 5)

Evaluated via [`tuner/hgemm_mi300x_autotune.py`](tuner/hgemm_mi300x_autotune.py) across DP, Two-Pass Split-K (`gsu=2,4,8`), and Single-Pass Stream-K (`--stream-k`) against `hipBLASLt` (best of top 5 heuristic candidates), with `0` validation mismatches across tested shapes.

| Matrix Size (`M x N x K`) | Workload Class | Auto-Tuned Tile & Mode (`init-random`) | `init-random` Ours / `hipBLASLt` (TFLOPS) | `% of hipBLASLt` | `init-const` Ours / `hipBLASLt` (TFLOPS) | `% of hipBLASLt` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `8192 x 8192 x 8192` | Aligned Large | `256x224x64` DTVA (`DP`) | 587.0 / 592.5 | **99.1%** | 787.0 / 793.5 | **99.2%** |
| `4096 x 4096 x 4096` | Aligned Large | `256x224x64` DTVA (`DP` / `Stream-K`) | 556.5 / 597.1 | **93.2%** | 714.0 / 743.0 | **96.1%** |
| `2048 x 2048 x 2048` | Aligned Medium | `128x128x64` DTVA (`DP`) | 312.7 / 380.1 | 82.3% | 360.2 / 478.8 | 75.2% |
| `4097 x 4096 x 4096` | Edge M | `256x224x64` DTVA (`Stream-K`) | 429.3 / 459.0 | **93.5%** | 477.7 / 589.9 | 81.0% |
| `4100 x 4100 x 4096` | Edge M+N | `256x224x64` DTVA (`Stream-K`) | 430.2 / 466.0 | **92.3%** | 503.3 / 561.5 | 89.6% |
| `4097 x 4097 x 4097` | Edge M+N+K | `256x128x64` `std_sgl` (`DP`) | 324.4 / 399.7 | **81.2%** | 390.5 / 497.3 | **78.5%** |
| `2051 x 2053 x 2055` | Prime Edge+Tail | `128x128x64` `std_sgl` (`DP`) | 241.7 / 291.3 | 83.0% | 271.3 / 379.6 | 71.5% |
| `1024 x 1024 x 8192` | Deep-K Small | `256x128x64` DTVA (`Split-K=8`) | 252.6 / 329.3 | 76.7% | 309.4 / 435.9 | 71.0% |
| `2048 x 2048 x 8192` | Deep-K Medium | `256x128x64` DTVA (`Split-K=2`) | 390.8 / 477.9 | 81.8% | 432.0 / 603.1 | 71.6% |

---

## Performance Benchmarks — AMD Instinct MI300X (`gfx942`) FlashAttention-2 Forward

Zero-transpose, register-resident FlashAttention-2 Forward kernel ([`generator/flash_attention.py`](generator/flash_attention.py)) evaluated via [`runner/fa2_runner.cpp`](runner/fa2_runner.cpp) on **AMD Instinct MI300X** (`D=128, B_r=64, B_c=64`, `next_free_vgpr=128` for 4 waves/SIMD) against **PyTorch `F.scaled_dot_product_attention` (`SDPBackend.FLASH_ATTENTION`)**, with `0` validation mismatches across FP16, BF16, MHA, GQA, and unaligned sequence lengths.

* **Key Design Highlights**:
  * **Zero-Transpose Register-Resident Online Softmax**: Computes $S^T = K Q^T$ via `v_mfma_f32_16x16x16`, reduces row-wise $\max$ and $\sum \exp$ purely in registers using two `ds_bpermute_b32` exchanges (`0` LDS round-trips), packs $P^T$ directly into `v_p_pack`, and accumulates $O^T \mathrel{+}= V^T P^T$.
  * **In-Register 4×4 $V$ Transpose & Double-Buffered `ds_read_b64`**: Transposes $V$ in-register via `v_perm_b32` while writing $V^T$ into bank-conflict-free LDS (`+4`-element stride), eliminating `ds_read_u16` and `s_nop` hazards in `MFMA2`.
  * **Overlapped Global Prefetch & Causal Load Balancing**: Overlaps `V` global loads with `MFMA1 + Softmax`, overlaps next-`K` global loads with `MFMA2`, skips `O_acc` rescaling on the first tile and masking on interior KV tiles, and reverses `wg_id_x` for causal workloads to eliminate tail-wave imbalance.

| Workload (`D=128`) | Dtype | Shape (`B, H_q:H_kv, S`) | Causal | Ours (ms / TFLOPS) | PyTorch SDPA (ms / TFLOPS) | `% of SDPA` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| MHA (Llama-2-7B) | **FP16** | `4, 32:32, 2048` | No | 0.919 / **299.1** | 0.889 / 309.3 | **96.7%** |
| MHA (Llama-2-7B) | **FP16** | `4, 32:32, 4096` | No | 3.458 / **318.0** | 3.321 / 331.1 | **96.0%** |
| MHA (Llama-2-7B) | **FP16** | `4, 32:32, 8192` | No | 13.506 / **325.6** | 13.746 / 319.9 | **101.8%** |
| MHA (Llama-2-7B) | **FP16** | `4, 32:32, 2048` | Yes | 0.647 / **212.5** | 0.651 / 211.3 | **100.6%** |
| MHA (Llama-2-7B) | **FP16** | `4, 32:32, 4096` | Yes | 2.328 / **236.2** | 4.021 / 136.8 | **172.7%** |
| MHA (Llama-2-7B) | **FP16** | `4, 32:32, 8192` | Yes | 8.092 / **271.8** | 7.936 / 277.1 | **98.1%** |
| GQA (Llama-3-8B) | **FP16** | `4, 32:8, 2048` | Yes | 0.618 / **222.4** | 0.626 / 219.6 | **101.3%** |
| GQA (Llama-3-8B) | **FP16** | `4, 32:8, 4096` | Yes | 2.011 / **273.5** | 3.977 / 138.3 | **197.8%** |
| GQA (Llama-3-70B) | **FP16** | `2, 64:8, 4096` | Yes | 2.006 / **274.1** | 3.523 / 156.1 | **175.6%** |
| GQA (Qwen2.5-7B) | **FP16** | `4, 28:4, 4096` | Yes | 1.760 / **273.4** | 3.291 / 146.2 | **187.0%** |
| GQA (LongCtx-16K) | **FP16** | `1, 32:8, 16384` | Yes | 8.079 / **272.2** | 7.955 / 276.5 | **98.5%** |
| MHA (Llama-2-7B) | **BF16** | `4, 32:32, 2048` | No | 0.920 / **298.9** | 0.939 / 292.6 | **102.2%** |
| MHA (Llama-2-7B) | **BF16** | `4, 32:32, 4096` | No | 3.433 / **320.3** | 3.372 / 326.1 | **98.2%** |
| MHA (Llama-2-7B) | **BF16** | `4, 32:32, 8192` | No | 13.528 / **325.1** | 14.116 / 311.6 | **104.3%** |
| GQA (Llama-3-8B) | **BF16** | `4, 32:8, 2048` | Yes | 0.629 / **218.7** | 0.677 / 203.0 | **107.7%** |
| GQA (Llama-3-8B) | **BF16** | `4, 32:8, 4096` | Yes | 2.043 / **269.2** | 2.154 / 255.3 | **105.4%** |
| GQA (Llama-3-70B) | **BF16** | `2, 64:8, 4096` | Yes | 2.022 / **271.9** | 2.030 / 270.8 | **100.4%** |
| GQA (Qwen2.5-7B) | **BF16** | `4, 28:4, 4096` | Yes | 1.794 / **268.3** | 1.775 / 271.0 | **99.0%** |
| GQA (LongCtx-16K) | **BF16** | `1, 32:8, 16384` | Yes | 8.327 / **264.1** | 7.633 / 288.1 | **91.7%** |
| MHA (Llama-2-7B) | **FP8** | `4, 32:32, 2048` | No | **0.599** / **458.6** | 0.889 / 309.3 *(FP16)* | **148.3%** |
| MHA (Llama-2-7B) | **FP8** | `4, 32:32, 4096` | No | **2.161** / **508.8** | 3.321 / 331.1 *(FP16)* | **153.7%** |
| MHA (Llama-2-7B) | **FP8** | `4, 32:32, 8192` | No | **8.467** / **519.4** | 13.746 / 319.9 *(FP16)* | **162.4%** |
| MHA (Llama-2-7B) | **FP8** | `4, 32:32, 8192` | Yes | **4.919** / **447.1** | 7.936 / 277.1 *(FP16)* | **161.4%** |
| GQA (Llama-3-8B) | **FP8** | `4, 32:8, 2048` | Yes | **0.413** / **332.9** | 0.626 / 219.6 *(FP16)* | **151.6%** |
| GQA (Llama-3-8B) | **FP8** | `4, 32:8, 4096` | Yes | **1.297** / **424.0** | 3.977 / 138.3 *(FP16)* | **306.6%** |
| GQA (Llama-3-70B) | **FP8** | `2, 64:8, 4096` | Yes | **1.287** / **427.4** | 3.523 / 156.1 *(FP16)* | **273.8%** |
| GQA (Qwen2.5-7B) | **FP8** | `4, 28:4, 4096` | Yes | **1.129** / **426.2** | 3.291 / 146.2 *(FP16)* | **291.5%** |
| GQA (LongCtx-16K) | **FP8** | `1, 32:8, 16384` | Yes | **4.742** / **463.8** | 7.955 / 276.5 *(FP16)* | **167.8%** |

---

## Performance Benchmarks — AMD Instinct MI300X (`gfx942`) FlashDecoding (Split-KV Decode, $S_q = 1$)

Two-pass Split-KV FlashDecoding kernel ([`generator/flash_decoding.py`](generator/flash_decoding.py)) evaluated via [`runner/flash_decoding_runner.cpp`](runner/flash_decoding_runner.cpp) on **AMD Instinct MI300X** (`D=128`, `num_waves=4`, sub-group 16-lane reduction via `ds_bpermute_b32` + cross-subgroup LDS merge + Pass 2 LSE reduction) against **PyTorch `F.scaled_dot_product_attention`**, with `0` validation mismatches across FP16, BF16, GQA, and unaligned `S_kv`.

| Workload (`D=128, S_q=1`) | Dtype | Shape (`B, H_q:H_kv, S_kv`) | Splits | Ours (ms / GB/s) | PyTorch SDPA (ms / GB/s) | Speedup |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Llama-3-8B (`B=1`) | **FP16** | `1, 32:8, 4096` | 16 | **0.031** / 537.9 | 0.184 / 91.3 | **5.89x** |
| Llama-3-8B (`B=1`) | **FP16** | `1, 32:8, 16384` | 16 | **0.074** / 907.1 | 0.720 / 93.2 | **9.74x** |
| Llama-3-70B (`B=1`) | **FP16** | `1, 64:8, 8192` | 16 | **0.063** / 531.9 | 0.550 / 61.1 | **8.71x** |
| Qwen2.5-7B (`B=1`) | **FP16** | `1, 28:4, 8192` | 16 | **0.041** / 407.3 | 0.364 / 46.2 | **8.82x** |
| Llama-3-8B (`B=8`) | **FP16** | `8, 32:8, 4096` | 4 | **0.122** / 1,104.4 | 0.201 / 669.8 | **1.65x** |
| Llama-3-8B (`B=8`) | **FP16** | `8, 32:8, 8192` | 4 | **0.219** / 1,228.3 | 0.383 / 700.9 | **1.75x** |
| Llama-3-70B (`B=8`) | **FP16** | `8, 64:8, 8192` | 4 | **0.301** / 891.5 | 0.589 / 455.9 | **1.96x** |
| Llama-3-8B (`B=1`) | **BF16** | `1, 32:8, 4096` | 16 | **0.031** / 548.8 | 0.188 / 89.6 | **6.13x** |
| Llama-3-8B (`B=1`) | **BF16** | `1, 32:8, 16384` | 16 | **0.073** / 918.8 | 0.735 / 91.3 | **10.06x** |
| Llama-3-70B (`B=1`) | **BF16** | `1, 64:8, 8192` | 16 | **0.058** / 578.1 | 0.371 / 90.4 | **6.39x** |
| Qwen2.5-7B (`B=1`) | **BF16** | `1, 28:4, 8192` | 16 | **0.042** / 399.9 | 0.559 / 30.0 | **13.31x** |
| Llama-3-8B (`B=8`) | **BF16** | `8, 32:8, 4096` | 4 | **0.106** / 1,272.1 | 0.207 / 647.7 | **1.96x** |
| Llama-3-8B (`B=8`) | **BF16** | `8, 32:8, 8192` | 4 | **0.203** / **1,323.9** | 0.390 / 688.2 | **1.92x** |
| Llama-3-70B (`B=8`) | **BF16** | `8, 64:8, 8192` | 4 | **0.289** / 928.5 | 0.619 / 434.0 | **2.14x** |

---

## Performance Benchmarks — AMD Instinct MI210 (`gfx90a`) SGEMM

Benchmarked on **AMD Instinct MI210** (CDNA 2 `gfx90a`, 104 Compute Units, 64 GB HBM2e, FP32 MFMA Peak ~45.3 TFLOPS) against **AMD `rocBLAS`**.

![AMD Instinct MI210 SGEMM Performance](docs/images/mi210_sgemm_benchmark.png)

### 1. 4K Matrix Evaluation ($4096 \times 4096 \times 4096$)

* **Kernel Configuration**: `b256x128x16_wg2x2_wt4x2_mfma32x32x2_sgl_vs2`
* **Grid Occupancy**: $16 \times 32 = 512$ workgroups dispatched across 104 CUs ($4.92$ waves/CU $\implies$ **98.5% scheduling efficiency**).

| Transpose Mode | Kernel Symbol | Time (ms) | Throughput (TFLOPS) | `rocBLAS` Baseline | Relative to `rocBLAS` |
|:---:|:---|:---:|:---:|:---:|:---:|
| **NN** | `sgemm_nn_b256x128x16_wg2x2_wt4x2_mfma32x32x2_sgl_vs2` | 3.979 ms | **34.54 TFLOPS** | ~33.60 TFLOPS | **102.8%** (+2.8%) |
| **NT** | `sgemm_nt_b256x128x16_wg2x2_wt4x2_mfma32x32x2_sgl_vs2` | 3.956 ms | **34.74 TFLOPS** | ~33.60 TFLOPS | **103.4%** (+3.4%) |
| **TN** | `sgemm_tn_b256x128x16_wg2x2_wt4x2_mfma32x32x2_sgl_vs2` | 4.060 ms | **33.85 TFLOPS** | ~33.60 TFLOPS | **100.7%** (+0.7%) |
| **TT** | `sgemm_tt_b256x128x16_wg2x2_wt4x2_mfma32x32x2_sgl_vs2` | 4.035 ms | **34.06 TFLOPS** | ~33.60 TFLOPS | **101.4%** (+1.4%) |

### 2. 2K Matrix Evaluation ($2048 \times 2048 \times 2048$) — Tail-Wave Elimination + WGM

```mermaid
graph LR
    subgraph sg1 ["Linear 1D Grid Launch"]
        A1["WG(0,0)"] --> A2["WG(1,0)"] --> A3["WG(2,0)"] --> A4["WG(3,0) ..."]
        style A1 fill:#ffebee,stroke:#c62828
        style A2 fill:#ffebee,stroke:#c62828
        style A3 fill:#ffebee,stroke:#c62828
        style A4 fill:#ffebee,stroke:#c62828
    end
    subgraph sg2 ["2D Workgroup Mapping (wgm=8)"]
        B1["WG(0,0)"] --- B2["WG(0,1)"]
        B3["WG(1,0)"] --- B4["WG(1,1)"]
        B5["2D Tile Locality (Shared L2 Cache Lines)"]
        style B1 fill:#e8f5e9,stroke:#2e7d32
        style B2 fill:#e8f5e9,stroke:#2e7d32
        style B3 fill:#e8f5e9,stroke:#2e7d32
        style B4 fill:#e8f5e9,stroke:#2e7d32
        style B5 fill:#e3f2fd,stroke:#1565c0
    end
```

| Transpose Mode | Kernel Symbol | Time (ms) | Throughput (TFLOPS) | `rocBLAS` Baseline | % of `rocBLAS` | Scheduling Analysis |
|:---:|:---|:---:|:---:|:---:|:---:|:---|
| **NN (Tail-Stall)** | `sgemm_nn_b256x128x16_sgl_vs2` | 0.758 ms | 22.68 TFLOPS | ~35.00 TFLOPS | 64.8% | 128 WGs on 104 CUs (80 CUs idle in tail wave) |
| **NN (Optimized)** | `sgemm_nn_b128x64x16_sgl_vs2_wgm8` | 0.528 ms | **32.52 TFLOPS** | ~35.00 TFLOPS | **92.9%** | 512 WGs (98.5% CU occupancy) + WGM=8 L2 reuse |
| **NT (Optimized)** | `sgemm_nt_b128x64x16_sgl_vs2_wgm8` | 0.544 ms | **31.58 TFLOPS** | ~35.00 TFLOPS | **90.2%** | 512 WGs (98.5% CU occupancy) + WGM=8 L2 reuse |
| **TN (Optimized)** | `sgemm_tn_b128x64x16_sgl_vs2_wgm8` | 0.579 ms | **29.69 TFLOPS** | ~35.00 TFLOPS | **84.8%** | 512 WGs (98.5% CU occupancy) + WGM=8 L2 reuse |
| **TT (Optimized)** | `sgemm_tt_b128x64x16_sgl_vs2_wgm8` | 0.563 ms | **30.51 TFLOPS** | ~35.00 TFLOPS | **87.2%** | 512 WGs (98.5% CU occupancy) + WGM=8 L2 reuse |

---

## Directory Structure

```
amdgpu-arch-gemm/
├── generator/
│   ├── dsl/
│   │   ├── kernel.py          # Declarative GemmKernel DSL interface
│   │   ├── bundle.py          # GemmKernelBundle for multi-kernel compilation & [dispatch]
│   │   ├── selector.py        # Two-tier KernelSelector (exact [dispatch] + CU/tile heuristic)
│   │   ├── tensor.py          # Tensor descriptors & data types
│   │   └── operation.py       # Matmul operation definitions
│   ├── atoms.py               # Hardware MFMA compute atoms (INT8, FP8/BF8, BF16, FP16, TF32, FP32)
│   ├── config.py              # DataType, GemmSolutionConfig, and LDS padding solvers
│   ├── epilogue.py            # Pipelined epilogue, FP16/BF16 pack/unpack & fused activations
│   ├── isa.py                 # GpuContext & AMDGPU ISA instruction definitions
│   ├── target_spec.py         # Target GPU architectures (gfx90a, gfx942)
│   ├── scheduler.py           # Instruction schedulers (COLUMN_PIPELINE, waitcnt tracking)
│   ├── reg_allocator.py       # Register allocation & liveness tracking
│   ├── flash_attention.py     # Zero-transpose FlashAttention-2 Forward (gfx942)
│   ├── flash_decoding.py      # Two-pass Split-KV FlashDecoding for LLM decode (gfx942)
│   └── generator.py           # Core AST instruction generation & bundle assembly logic
├── vm/
│   └── gcn_virtual_machine.py # Python-based GCN instruction emulator & simulator
├── pytorch_ext/
│   ├── __init__.py            # Public PyTorch attention & FusedLlamaModel exports
│   ├── csrc/
│   │   ├── amdgpu_arch_ops.cpp # Thin C++ TORCH_LIBRARY dispatch & workspace cache
│   │   └── fused_llama_kernels.hip # Fused RMSNorm+Res, SwiGLU & RoPE+KV-Write (BF16/FP8)
│   ├── fused_ops.py           # JIT hipcc loader for fused Llama HIP kernels
│   ├── llama_fused.py         # Full-fusion FusedLlamaModel runner (Prefill + Decode)
│   ├── hip_driver.py          # Zero-build ctypes libamdhip64.so fallback wrapper
│   └── ops.py                 # torch.library custom ops, FakeTensor & .co disk cache
├── benchmark/
│   ├── llama_benchmark.py     # Real Meta-Llama-3-8B attention-hook benchmark
│   └── llama_fused_benchmark.py # Phase 1 FusedLlamaModel Eager & HIP Graph benchmark
├── docs/
│   └── assets/                # SVG performance charts for MI300X GEMM & Llama-3-8B
├── runner/
│   ├── Utils/                 # TOML and buffer helper headers for HIP
│   ├── generator_runner.cpp   # C++ driver supporting --auto, --all, --alpha, and validation
│   ├── fa2_runner.cpp         # HIP FlashAttention-2 Forward benchmark & validation runner
│   ├── flash_decoding_runner.cpp # HIP FlashDecoding Split-KV benchmark & validation runner
│   └── CMakeLists.txt         # Build definition for the runners
├── tuner/
│   └── sgemm_tuner.py         # High-throughput bundled auto-tuner over GEMM configurations
└── test/
    ├── test_int8.py           # INT8 (I8 -> I32/BF16) VM & gfx942 codegen/compile tests
    ├── test_fp8.py            # FP8 E4M3FNUZ VM & gfx942 codegen/compile tests
    ├── test_bf8.py            # BF8 E5M2FNUZ & mixed FP8/BF8 VM & compile tests
    ├── test_bf16.py           # BF16 VM & gfx942 codegen/compile tests
    ├── test_tf32.py           # TF32 (XF32) VM & gfx942 codegen/compile tests
    ├── test_epilogue_fusion.py # Fused ReLU/SiLU/GELU VM & codegen/compile tests
    ├── test_epilogue_output_types.py # FP16/BF16 output pack/unpack VM & compile tests
    ├── test_hgemm.py          # HGEMM TN/NT/NN DTVA PGR2 & conflict-free LDS tests
    ├── test_selector.py       # KernelSelector & TOML [dispatch] tests
    ├── test_bundle.py         # Multi-kernel bundle & canonical naming tests
    ├── test_dsl_kernel.py     # GEMM DSL interface unit tests
    ├── test_gfx942.py         # CDNA 3 (gfx942) codegen & VM tests
    ├── test_wgm_bundle.py     # Workgroup mapping & XCC swizzling tests
    ├── test_flash_attention.py # FlashAttention-2 Forward VM & gfx942 compile tests
    ├── test_flash_decoding.py  # FlashDecoding Split-KV VM & gfx942 compile tests
    ├── test_pytorch_ops.py    # PyTorch custom op, .co cache & FakeTensor tests
    ├── test_vm.py             # Instruction-level & full GEMM VM emulation tests
    └── ...                    # Atoms, layouts, multi-arch, reg allocator, scheduler, SGEMM
```

---

## Getting Started

### 1. Requirements
- **Assembly Generation & Software VM Simulation (No GPU required)**: Python 3.10+
  ```bash
  pip install -r requirements.txt -r requirements-test.txt
  ```
- **Hardware Compilation & Execution**: ROCm (`/opt/rocm/llvm/bin/clang++`, `hipcc`) and CMake 3.16+.

### 2. Running the Test Suite (No GPU Required)
Run all **254+ unit tests** covering instruction-level VM emulation, INT8/FP8/BF8/BF16/HGEMM/TF32/SGEMM/FlashAttention-2 (FP16/BF16/FP8)/FlashDecoding (Contiguous, FP8-KV, Paged `block_table`)/PyTorch custom op caching, fused epilogues, FP16/BF16 outputs, schedulers, WGM/XCC, and `KernelSelector`:
```bash
PYTHONPATH=. pytest
```

### 3. Declarative DSL, Bundling & `KernelSelector`
```python
from generator.dsl import GemmKernel, GemmKernelBundle, KernelSelector, Tensor, LayoutType
from generator.atoms import MFMA_F32_16x16x16_F16
from generator.target_spec import GFX942
from generator.generator import DataType
from generator.scheduler import SchedulingPolicy

bundle = GemmKernelBundle("mi300_bundle", target=GFX942)

for block_tile, wt in [((256, 224, 64), (4, 14)), ((256, 128, 64), (4, 8)), ((128, 128, 64), (2, 8))]:
    k = GemmKernel(name=f"hgemm_tn_{block_tile[0]}x{block_tile[1]}x{block_tile[2]}", target=GFX942)
    k.set_inputs(
        A=Tensor(shape=(block_tile[0], block_tile[2]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        B=Tensor(shape=(block_tile[2], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
        C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
    ).set_transposes(trans_a=True, trans_b=False).set_tiling(
        block_tile=block_tile, wave_group=(4, 1), wave_tiling=wt
    ).bind_atoms(mma=MFMA_F32_16x16x16_F16()).set_schedule(
        vmem_stages=1, single_buffer_lds=False, barrier_reduction=True,
        vector_ds_read=True, ds_read_b128=True, direct_to_vgpr_a=True,
        lds_pad_b=16, lds_block_size_per_pad_b=256, vwb=2, dtva_pgr2=True,
        scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
    )
    bundle.add(k)

bundle.compile(output_folder="out_bundle")

# Query best kernel for any shape (Layer 1 [dispatch] + Layer 2 CU/tile heuristic)
selector = KernelSelector.from_toml("out_bundle/mi300_bundle.toml", num_cus=304)
kernel_name, source = selector.select(8192, 2432, 8192)
```

### 4. Building & Running `GeneratorRunner`
```bash
mkdir -p build && cd build
cmake ../runner && make
```
Run single-kernel validation, batch benchmarking, or automatic size-to-kernel selection:
```bash
# Automatic kernel selection (--auto) on arbitrary shape
./GeneratorRunner out_bundle/mi300_bundle.co out_bundle/mi300_bundle.toml 8192 2432 8192 20 50 0 --auto

# Benchmark all bundled kernels in-process (random FP16 or --init-const)
./GeneratorRunner out_bundle/mi300_bundle.co out_bundle/mi300_bundle.toml 8192 8192 8192 20 50 0 --all 0.0
./GeneratorRunner out_bundle/mi300_bundle.co out_bundle/mi300_bundle.toml 8192 8192 8192 20 50 0 --all 0.0 --init-const

# Numerical validation against CPU reference
./GeneratorRunner out_bundle/mi300_bundle.co out_bundle/mi300_bundle.toml 8192 8192 8192 1 1 1 <kernel_name> 0.0
```

### 5. Drop-In Release Package (`amdgpu_arch`) & Low-Level Custom Ops (`pytorch_ext`)
See [Quickstart: Drop-In LLM Acceleration](#quickstart-drop-in-llm-acceleration-1-line-of-code) for `amdgpu_arch.optimize()`, `attn_implementation="amdgpu_arch"`, and `amdgpu_arch.sdpa_kernel()`.

Low-level custom op API (`pytorch_ext`):

```python
import torch
import pytorch_ext
from pytorch_ext.llama_fused import FusedLlamaModel

# Unified attention() auto-routes S_q == 1 (FP16/BF16) -> FlashDecoding, else -> FlashAttention-2
q = torch.randn(2, 32, 4096, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 8, 4096, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(2, 8, 4096, 128, device="cuda", dtype=torch.bfloat16)
out = pytorch_ext.attention(q, k, v, causal=True)

# FlashAttention-2 with SWA, chunked prefill offset, softcap, or FP8 E4M3FNUZ
out_swa = pytorch_ext.flash_attention(q, k, v, causal=True, window_size=4096, causal_offset=0, softcap=50.0)
out_fp8 = pytorch_ext.flash_attention(
    q.to(torch.float8_e4m3fnuz), k.to(torch.float8_e4m3fnuz), v.to(torch.float8_e4m3fnuz), causal=True
)

# Variable-length packed attention ([total_tokens, H, D] + cu_seqlens)
out_varlen = pytorch_ext.flash_attention_varlen(q_packed, k_packed, v_packed, cu_seqlens_q, cu_seqlens_k, causal=True)

# Decode (S_q == 1) & torch.compile(fullgraph=True)
compiled_attn = torch.compile(pytorch_ext.attention, fullgraph=True)
q_dec = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
out_dec = compiled_attn(q_dec, k, v)

# PagedAttention Decode (block_table + varlen seq_lens, [num_blocks, H_kv, 16, D])
out_paged = pytorch_ext.flash_decoding_paged(q_dec, k_pool, v_pool, block_table, seq_lens)

# Direct FusedLlamaModel wrapper (supports Llama, Qwen2/2.5, Qwen3, Mistral, Gemma-2/3)
fused_model = FusedLlamaModel.from_hf(hf_model, fp8_weights=True)
```

End-to-end PyTorch MI300X (`torch.cuda.Event`) vs. `F.scaled_dot_product_attention`:
- **Prefill BF16** (`B=2, H_q=32, H_kv=8, S=4096 / 8192, D=128, causal`): `1.057 / 3.502 ms` (**260.0 / 314.0 TFLOPS**, **1.19x–1.21x** vs. SDPA; `375.0 TFLOPS` non-causal)
- **Prefill FP8** (`B=2, H_q=32, H_kv=8, S=4096 / 8192, D=128, causal`): `0.678 / 2.383 ms` (**405.5 / 461.5 TFLOPS**, **1.78x–1.85x** faster than BF16 SDPA; `517.5 TFLOPS` non-causal)
- **Decode BF16** (`B=1, H_q=32, H_kv=8, S_kv=8192, D=128`): `0.056 ms` (**602.4 GB/s**, **6.65x** faster than SDPA)
- **PagedAttention 32-Layer Decode (`S_kv=8192`, `block_size=16`)**: `B=1` `0.96 ms` BF16 (**15.85x**) / `0.93 ms` FP8 (**16.37x**); `B=8` `3.82 ms` BF16 (**11.11x**) / `3.58 ms` FP8 (**11.85x**)
- **End-to-End Llama-3-8B Full-Fusion (`FusedLlamaModel`, `S_kv=4096 / 8192`)**:
  - **BF16 (`W16A16`)**: `B=1` **160.1 tok/s** (`3.55x` Eager) / **148.1 tok/s** (`4.39x` at 8K), `B=8` **924.4 tok/s**, **83/83 (`100%`)** greedy token match
  - **Full FP8 (`W8A8` + `FP8 KV`, 50% Weight & KV VRAM)**: `B=1` **191.6 tok/s** (`4.07x–4.23x`) / **175.1 tok/s** (`5.28x` at 8K), `B=8` **1,095.0 tok/s** (`2.93x`), Prefill **39,816 tok/s** (`1.71x–1.72x`)
