#!/usr/bin/env bash
# B3 + HeatCachePolicy stub (behavior == LRU until heat ranking is added).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

# Make out-of-tree policy importable as thermakv_heat_policy.HeatCachePolicy
export PYTHONPATH="${DSFORGE_ROOT}/wc/plugins${PYTHONPATH:+:$PYTHONPATH}"
# heat (default) | lru/stub for A/B fallback
export DSFORGE_HEAT_MODE="${DSFORGE_HEAT_MODE:-heat}"
echo "[dsforge] DSFORGE_HEAT_MODE=$DSFORGE_HEAT_MODE"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/b3_heat_serve_${STAMP}.log"

# W3: same-step sync reload budget (bytes per GPU). 0 disables.
export DSFORGE_SYNC_LOAD_BUDGET_BYTES="${DSFORGE_SYNC_LOAD_BUDGET_BYTES:-0}"
export DSFORGE_REQUIRE_WARM_FS="${DSFORGE_REQUIRE_WARM_FS:-0}"

KV_TRANSFER_CONFIG="$(
  python - <<'PY'
from vllm.v1.kv_offload.tiering.fs.presets import build_thermakv_b3_kv_transfer_config
import json, os
print(json.dumps(build_thermakv_b3_kv_transfer_config(
    root_dir=os.environ["DSFORGE_KV_CACHE_DIR"],
    cpu_bytes=int(os.environ["DSFORGE_CPU_OFFLOAD_BYTES"]),
    sync_load_budget_bytes=int(os.environ.get("DSFORGE_SYNC_LOAD_BUDGET_BYTES", "0")),
    require_warm_fs=os.environ.get("DSFORGE_REQUIRE_WARM_FS", "0") == "1",
    eviction_policy="HeatCachePolicy",
    cache_policy_module_path="thermakv_heat_policy",
), separators=(",", ":")))
PY
)"

# W4: long-prefill cap per step (0 = disabled). Optional batched-token budget.
export DSFORGE_LONG_PREFILL_THRESHOLD="${DSFORGE_LONG_PREFILL_THRESHOLD:-0}"
export DSFORGE_MAX_NUM_BATCHED_TOKENS="${DSFORGE_MAX_NUM_BATCHED_TOKENS:-}"

EXTRA_SCHED=()
if [[ -n "${DSFORGE_MAX_NUM_BATCHED_TOKENS}" ]]; then
  EXTRA_SCHED+=(--max-num-batched-tokens "$DSFORGE_MAX_NUM_BATCHED_TOKENS")
fi
EXTRA_SCHED+=(--long-prefill-token-threshold "$DSFORGE_LONG_PREFILL_THRESHOLD")

echo "[dsforge] starting B3+Heat on GPU $DSFORGE_GPU port $DSFORGE_PORT"
echo "[dsforge] cpu_offload_bytes=$DSFORGE_CPU_OFFLOAD_BYTES sync_load_budget_bytes=$DSFORGE_SYNC_LOAD_BUDGET_BYTES"
echo "[dsforge] long_prefill_token_threshold=$DSFORGE_LONG_PREFILL_THRESHOLD max_num_batched_tokens=${DSFORGE_MAX_NUM_BATCHED_TOKENS:-default}"
echo "[dsforge] PYTHONPATH includes wc/plugins"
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
  "${EXTRA_SCHED[@]}" \
  2>&1 | tee "$LOG"
