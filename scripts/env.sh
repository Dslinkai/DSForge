#!/usr/bin/env bash
# DSForge shared environment. Source from other scripts.
set -euo pipefail

# Resolve repo root (…/dsforge) from scripts/
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DSFORGE_REPO="${DSFORGE_REPO:-$(cd "$_SCRIPT_DIR/.." && pwd)}"

# Path to a checked-out / installed vLLM (tag v0.33.0 recommended for patches)
export DSFORGE_VLLM_ROOT="${DSFORGE_VLLM_ROOT:-${DSFORGE_ROOT:-}}"
export DSFORGE_ROOT="${DSFORGE_ROOT:-${DSFORGE_VLLM_ROOT:-}}"

# Optional conda/venv with vLLM + deps installed
export DSFORGE_ENV="${DSFORGE_ENV:-}"

export DSFORGE_GPU="${DSFORGE_GPU:-0}"
export DSFORGE_PORT="${DSFORGE_PORT:-8014}"
export DSFORGE_HOST="${DSFORGE_HOST:-127.0.0.1}"

export DSFORGE_MODEL_SMOKE="${DSFORGE_MODEL_SMOKE:-Qwen/Qwen2.5-7B-Instruct}"
export DSFORGE_MODEL_MAIN="${DSFORGE_MODEL_MAIN:-Qwen/Qwen2.5-14B-Instruct}"
export DSFORGE_MODEL="${DSFORGE_MODEL:-$DSFORGE_MODEL_MAIN}"
export DSFORGE_EAGLE_DRAFT="${DSFORGE_EAGLE_DRAFT:-}"

export DSFORGE_MAX_MODEL_LEN="${DSFORGE_MAX_MODEL_LEN:-18432}"
export DSFORGE_GPU_MEM_UTIL="${DSFORGE_GPU_MEM_UTIL:-0.90}"
export DSFORGE_KV_CACHE_DIR="${DSFORGE_KV_CACHE_DIR:-/tmp/dsforge_kv_cache}"
export DSFORGE_CPU_OFFLOAD_BYTES="${DSFORGE_CPU_OFFLOAD_BYTES:-10737418240}"
export DSFORGE_SYNC_LOAD_BUDGET_BYTES="${DSFORGE_SYNC_LOAD_BUDGET_BYTES:-0}"
export DSFORGE_LONG_PREFILL_THRESHOLD="${DSFORGE_LONG_PREFILL_THRESHOLD:-0}"
export DSFORGE_SPECULATIVE_CONFIG="${DSFORGE_SPECULATIVE_CONFIG:-}"
export DSFORGE_ENABLE_EPLB="${DSFORGE_ENABLE_EPLB:-0}"

export DSFORGE_LOG_DIR="${DSFORGE_LOG_DIR:-$DSFORGE_REPO/logs}"
export DSFORGE_RESULT_DIR="${DSFORGE_RESULT_DIR:-$DSFORGE_REPO/results}"

mkdir -p "$DSFORGE_KV_CACHE_DIR" "$DSFORGE_LOG_DIR" "$DSFORGE_RESULT_DIR"

if [[ -n "${DSFORGE_ENV}" && -f "${DSFORGE_ENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${DSFORGE_ENV}/bin/activate"
elif [[ -n "${CONDA_ROOT:-}" && -f "${CONDA_ROOT}/etc/profile.d/conda.sh" && -n "${DSFORGE_ENV}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate "$DSFORGE_ENV"
fi

export CUDA_VISIBLE_DEVICES="$DSFORGE_GPU"
export VLLM_WORKER_MULTIPROCESS_METHOD="${VLLM_WORKER_MULTIPROCESS_METHOD:-spawn}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

# Out-of-tree plugins
export PYTHONPATH="${DSFORGE_REPO}/plugins${PYTHONPATH:+:$PYTHONPATH}"

echo "[dsforge] repo=$DSFORGE_REPO gpu=$DSFORGE_GPU port=$DSFORGE_PORT model=$DSFORGE_MODEL"
