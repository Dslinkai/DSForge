#!/usr/bin/env bash
# B3: baseline + OffloadingConnector (LRU) + optional FS secondary tier.
# Config JSON comes from vllm.v1.kv_offload.tiering.fs.presets (T3 single source).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/b3_serve_${STAMP}.log"

# W3: same-step sync reload budget (bytes per GPU). 0 disables.
export DSFORGE_SYNC_LOAD_BUDGET_BYTES="${DSFORGE_SYNC_LOAD_BUDGET_BYTES:-0}"
# 1 = FS secondary tier (default, historical B3). 0 = CPU tier only (ablation).
export DSFORGE_OFFLOAD_ENABLE_FS="${DSFORGE_OFFLOAD_ENABLE_FS:-1}"
# 1 = refuse start if FS root has no .bin blocks (short-tail needs warm pool).
export DSFORGE_REQUIRE_WARM_FS="${DSFORGE_REQUIRE_WARM_FS:-0}"

if [[ "$DSFORGE_OFFLOAD_ENABLE_FS" == "1" ]]; then
  B3_LABEL="Offload+LRU+FS"
else
  B3_LABEL="Offload+LRU+CPU-only"
fi

KV_TRANSFER_CONFIG="$(
  python -m vllm.v1.kv_offload.tiering.fs.presets \
    --root-dir "${DSFORGE_KV_CACHE_DIR}" \
    --cpu-bytes "${DSFORGE_CPU_OFFLOAD_BYTES}" \
    --enable-fs "${DSFORGE_OFFLOAD_ENABLE_FS}" \
    --sync-load-budget-bytes "${DSFORGE_SYNC_LOAD_BUDGET_BYTES}" \
    --require-warm-fs "${DSFORGE_REQUIRE_WARM_FS}"
)"

EXTRA_ARGS=()
if [[ -n "${DSFORGE_KV_CACHE_DTYPE:-}" ]]; then
  EXTRA_ARGS+=(--kv-cache-dtype "$DSFORGE_KV_CACHE_DTYPE")
fi
if [[ -n "${DSFORGE_LONG_PREFILL_THRESHOLD:-}" ]]; then
  EXTRA_ARGS+=(--long-prefill-token-threshold "$DSFORGE_LONG_PREFILL_THRESHOLD")
fi

echo "[dsforge] starting B3 ($B3_LABEL) on GPU $DSFORGE_GPU port $DSFORGE_PORT"
echo "[dsforge] cpu_offload_bytes=$DSFORGE_CPU_OFFLOAD_BYTES sync_load_budget_bytes=$DSFORGE_SYNC_LOAD_BUDGET_BYTES enable_fs=$DSFORGE_OFFLOAD_ENABLE_FS require_warm_fs=$DSFORGE_REQUIRE_WARM_FS"
echo "[dsforge] kv_cache_dir=$DSFORGE_KV_CACHE_DIR kv_cache_dtype=${DSFORGE_KV_CACHE_DTYPE:-default}"
echo "[dsforge] log -> $LOG"

exec vllm serve "$DSFORGE_MODEL" \
  --host "$DSFORGE_HOST" \
  --port "$DSFORGE_PORT" \
  --dtype bfloat16 \
  --max-model-len "$DSFORGE_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$DSFORGE_GPU_MEM_UTIL" \
  --enable-prefix-caching \
  --trust-remote-code \
  --disable-log-requests \
  --kv-transfer-config "$KV_TRANSFER_CONFIG" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$LOG"
