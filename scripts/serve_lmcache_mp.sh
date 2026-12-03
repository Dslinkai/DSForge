#!/usr/bin/env bash
# LMCache MP client — D-02 external KV (first-touch + post-evict meas restore).
#
# Evidence (wc/experiments):
#   - F1b/G1b: cross-instance **first-touch** with large L1
#   - F1 warm→meas (no GPU eviction): meas **no** win vs isolated (APC already hot)
#   - F2b warm→distract→meas: with L1=40, meas ≈1.63× vs no_offload after GPU eviction;
#     L1=5 → benefit gone (SHARED evicted from MP)
#
# Prerequisite — start server first (default L1=40):
#   CUDA_VISIBLE_DEVICES=<all client GPUs> bash wc/scripts/serve_lmcache_mp_server.sh
#
# Usage:
#   DSFORGE_GPU=5 DSFORGE_PORT=8016 bash wc/scripts/serve_lmcache_mp.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

export LMCACHE_DISABLE_BANNER="${LMCACHE_DISABLE_BANNER:-1}"
export DSFORGE_MAX_MODEL_LEN="${DSFORGE_MAX_MODEL_LEN:-8192}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/lmcache_mp_serve_${STAMP}.log"

echo "[dsforge] LMCache MP client GPU=$DSFORGE_GPU port=$DSFORGE_PORT max_model_len=$DSFORGE_MAX_MODEL_LEN"
echo "[dsforge] expects lmcache server (prefer L1>=40 GiB; see serve_lmcache_mp_server.sh)"
echo "[dsforge] log -> $LOG"

exec vllm serve "$DSFORGE_MODEL" \
  --host "$DSFORGE_HOST" \
  --port "$DSFORGE_PORT" \
  --dtype bfloat16 \
  --max-model-len "$DSFORGE_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$DSFORGE_GPU_MEM_UTIL" \
  --trust-remote-code \
  --disable-log-requests \
  --kv-offloading-size "${DSFORGE_LMCACHE_OFFLOAD_GIB:-5}" \
  --kv-offloading-backend lmcache \
  --disable-hybrid-kv-cache-manager \
  2>&1 | tee "$LOG"
