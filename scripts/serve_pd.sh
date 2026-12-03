#!/usr/bin/env bash
# W6: one PD role via in-tree ExampleConnector (shared directory KV).
# DSFORGE_PD_ROLE=prefill|decode  DSFORGE_GPU / DSFORGE_PORT set by caller.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

ROLE="${DSFORGE_PD_ROLE:?set DSFORGE_PD_ROLE=prefill|decode}"
case "$ROLE" in
  prefill) KV_ROLE=kv_producer ;;
  decode) KV_ROLE=kv_consumer ;;
  *) echo "bad role $ROLE" >&2; exit 1 ;;
esac

export DSFORGE_PD_STORAGE="${DSFORGE_PD_STORAGE:-${DSFORGE_PD_STORAGE:-/tmp/dsforge_pd_kv}}"
mkdir -p "$DSFORGE_PD_STORAGE"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/pd_${ROLE}_${STAMP}.log"

KV_TRANSFER_CONFIG=$(cat <<EOF
{
  "kv_connector": "ExampleConnector",
  "kv_role": "${KV_ROLE}",
  "kv_connector_extra_config": {
    "shared_storage_path": "${DSFORGE_PD_STORAGE}"
  }
}
EOF
)

echo "[dsforge] PD role=$ROLE gpu=$DSFORGE_GPU port=$DSFORGE_PORT kv_role=$KV_ROLE"
echo "[dsforge] storage=$DSFORGE_PD_STORAGE"
echo "[dsforge] log -> $LOG"

exec vllm serve "$DSFORGE_MODEL" \
  --host "$DSFORGE_HOST" \
  --port "$DSFORGE_PORT" \
  --dtype bfloat16 \
  --max-model-len "$DSFORGE_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$DSFORGE_GPU_MEM_UTIL" \
  --trust-remote-code \
  --disable-log-requests \
  --kv-transfer-config "$KV_TRANSFER_CONFIG" \
  2>&1 | tee "$LOG"
