#!/usr/bin/env bash
# W7: Qwen3-30B-A3B on two GPUs with expert parallel + EPLB.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

# env.sh defaults DSFORGE_MODEL to the 14B baseline. This serve is the MoE run.
export DSFORGE_MODEL="${DSFORGE_MODEL_MOE:-Qwen/Qwen3-30B-A3B}"
export DSFORGE_GPUS="${DSFORGE_GPUS:-5,6}"
export DSFORGE_TP="${DSFORGE_TP:-2}"
export DSFORGE_MAX_MODEL_LEN=8192
export CUDA_VISIBLE_DEVICES="$DSFORGE_GPUS"
# GPU5/6 have no working P2P; other jobs on this host disable it.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/moe_eplb_${STAMP}.log"

# 1 = EPLB on. 0 = expert parallel only. Freeze default is off.
export DSFORGE_ENABLE_EPLB="${DSFORGE_ENABLE_EPLB:-0}"
EPLB_ARGS=()
if [[ "$DSFORGE_ENABLE_EPLB" == "1" ]]; then
  EPLB_CONFIG='{"window_size":50,"step_interval":80,"num_redundant_experts":2,"log_balancedness":true,"log_balancedness_interval":20}'
  EPLB_ARGS+=(--enable-eplb --eplb-config "$EPLB_CONFIG")
else
  EPLB_CONFIG=off
fi

echo "[dsforge] MoE gpus=$DSFORGE_GPUS tp=$DSFORGE_TP port=$DSFORGE_PORT model=$DSFORGE_MODEL eplb=$EPLB_CONFIG"
echo "[dsforge] log -> $LOG"

exec vllm serve "$DSFORGE_MODEL" \
  --host "$DSFORGE_HOST" \
  --port "$DSFORGE_PORT" \
  --tensor-parallel-size "$DSFORGE_TP" \
  --disable-custom-all-reduce \
  --enable-expert-parallel \
  "${EPLB_ARGS[@]}" \
  --dtype bfloat16 \
  --max-model-len "$DSFORGE_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$DSFORGE_GPU_MEM_UTIL" \
  --trust-remote-code \
  --disable-log-requests \
  2>&1 | tee "$LOG"
