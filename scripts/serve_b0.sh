#!/usr/bin/env bash
# B0: baseline vLLM serve (prefix caching on, no KV offload connector).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/b0_serve_${STAMP}.log"

# W5: JSON speculative config, or empty to disable.
export DSFORGE_SPECULATIVE_CONFIG="${DSFORGE_SPECULATIVE_CONFIG:-}"
SPEC_ARGS=()
if [[ -n "$DSFORGE_SPECULATIVE_CONFIG" ]]; then
  SPEC_ARGS+=(--speculative-config "$DSFORGE_SPECULATIVE_CONFIG")
fi

# 0 disables the long-prefill cap.
export DSFORGE_LONG_PREFILL_THRESHOLD="${DSFORGE_LONG_PREFILL_THRESHOLD:-0}"

EXTRA_ARGS=()
if [[ -n "${DSFORGE_KV_CACHE_DTYPE:-}" ]]; then
  EXTRA_ARGS+=(--kv-cache-dtype "$DSFORGE_KV_CACHE_DTYPE")
fi
if [[ -n "${DSFORGE_MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  EXTRA_ARGS+=(--max-num-batched-tokens "$DSFORGE_MAX_NUM_BATCHED_TOKENS")
fi
# Default on. Set DSFORGE_ENABLE_PREFIX_CACHING=0 to disable APC.
# V1 defaults enable_prefix_caching=True, so off must pass --no-enable-prefix-caching.
export DSFORGE_ENABLE_PREFIX_CACHING="${DSFORGE_ENABLE_PREFIX_CACHING:-1}"
if [[ "$DSFORGE_ENABLE_PREFIX_CACHING" == "1" ]]; then
  EXTRA_ARGS+=(--enable-prefix-caching)
else
  EXTRA_ARGS+=(--no-enable-prefix-caching)
fi
# Set DSFORGE_ENFORCE_EAGER=1 to disable CUDA Graph / piecewise capture.
export DSFORGE_ENFORCE_EAGER="${DSFORGE_ENFORCE_EAGER:-0}"
if [[ "$DSFORGE_ENFORCE_EAGER" == "1" ]]; then
  EXTRA_ARGS+=(--enforce-eager)
fi
if [[ -n "${DSFORGE_COMPILATION_CONFIG:-}" ]]; then
  EXTRA_ARGS+=(--compilation-config "$DSFORGE_COMPILATION_CONFIG")
fi
# Scheduler policy: fcfs (default) | priority  (TF-10 / SlackBatch)
export DSFORGE_SCHEDULING_POLICY="${DSFORGE_SCHEDULING_POLICY:-}"
if [[ -n "$DSFORGE_SCHEDULING_POLICY" ]]; then
  EXTRA_ARGS+=(--scheduling-policy "$DSFORGE_SCHEDULING_POLICY")
fi

echo "[dsforge] starting B0 on GPU $DSFORGE_GPU port $DSFORGE_PORT"
echo "[dsforge] speculative_config=${DSFORGE_SPECULATIVE_CONFIG:-off} long_prefill_token_threshold=$DSFORGE_LONG_PREFILL_THRESHOLD"
echo "[dsforge] kv_cache_dtype=${DSFORGE_KV_CACHE_DTYPE:-default} max_num_batched_tokens=${DSFORGE_MAX_NUM_BATCHED_TOKENS:-default}"
echo "[dsforge] prefix_caching=$DSFORGE_ENABLE_PREFIX_CACHING enforce_eager=$DSFORGE_ENFORCE_EAGER"
echo "[dsforge] compilation_config=${DSFORGE_COMPILATION_CONFIG:-default}"
echo "[dsforge] scheduling_policy=${DSFORGE_SCHEDULING_POLICY:-fcfs}"
echo "[dsforge] log -> $LOG"

exec vllm serve "$DSFORGE_MODEL" \
  --host "$DSFORGE_HOST" \
  --port "$DSFORGE_PORT" \
  --dtype bfloat16 \
  --max-model-len "$DSFORGE_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$DSFORGE_GPU_MEM_UTIL" \
  --trust-remote-code \
  --disable-log-requests \
  --long-prefill-token-threshold "$DSFORGE_LONG_PREFILL_THRESHOLD" \
  "${EXTRA_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  2>&1 | tee "$LOG"
