#!/usr/bin/env bash
set -e

# ==============================================================================
# Fastest TN HGEMM Benchmark Runner (MI300X / GFX942)
# Kernel: hgemm_tn_256x224x64_wt4x14_dtva_sgl_p16 (Decoupled ds->buf / 521+ TFLOPS)
# Expected Peak Performance: ~520-525 TFLOPS at 8192x8192x8192
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

KERNEL_NAME="hgemm_tn_256x224x64_wt4x14_dtva_sgl_p16"
CO_FILE="out_dtva_v14/mi300_dtva_v4_gfx942.co"
TOML_FILE="out_dtva_v14/mi300_dtva_v4_gfx942.toml"
BUILD_BIN="build/GeneratorRunner"

# Arguments:
# $1: M (default 8192)
# $2: N (default: same as M)
# $3: K (default: same as M)
# $4: Warmup iterations (default 10)
# $5: Timing iterations (default 50)
# $6: Validate against naive (0 = off, 1 = on; default 0)

M="${1:-8192}"
N="${2:-${M}}"
K="${3:-${M}}"
WARMUP="${4:-10}"
ITERS="${5:-50}"
VALIDATE="${6:-0}"

# Auto-build GeneratorRunner if not present
if [ ! -f "${BUILD_BIN}" ]; then
    echo "[*] GeneratorRunner binary not found. Building..."
    cmake -B build runner
    cmake --build build -j$(nproc)
fi

if [ ! -f "${CO_FILE}" ] || [ ! -f "${TOML_FILE}" ]; then
    echo "[!] Error: Compiled code object (${CO_FILE}) or config (${TOML_FILE}) missing!"
    exit 1
fi

echo "================================================================================"
echo "  Fastest TN HGEMM Benchmark Runner on AMD MI300X (GFX942)"
echo "================================================================================"
echo "  Kernel      : ${KERNEL_NAME}"
echo "  Matrix Size : M=${M}, N=${N}, K=${K}"
echo "  Iterations  : Warmup=${WARMUP}, Timing=${ITERS}"
echo "  Validate    : ${VALIDATE}"
if [ -n "${HIP_VISIBLE_DEVICES}" ]; then
    echo "  Device      : GPU ${HIP_VISIBLE_DEVICES}"
fi
echo "================================================================================"

exec "${BUILD_BIN}" "${CO_FILE}" "${TOML_FILE}" "${M}" "${N}" "${K}" "${WARMUP}" "${ITERS}" "${VALIDATE}" "${KERNEL_NAME}"
