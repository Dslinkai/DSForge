#!/usr/bin/env bash
# W6: one PD role via NixlConnector.
# DSFORGE_PD_ROLE=prefill|decode, plus DSFORGE_GPU / DSFORGE_PORT.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

ROLE="${DSFORGE_PD_ROLE:?set DSFORGE_PD_ROLE=prefill|decode}"
case "$ROLE" in
  prefill)
    KV_ROLE=kv_producer
    SIDE_PORT="${DSFORGE_NIXL_SIDE_PORT:-5600}"
    ;;
  decode)
    KV_ROLE=kv_consumer
    SIDE_PORT="${DSFORGE_NIXL_SIDE_PORT:-5601}"
    ;;
  *) echo "bad role $ROLE" >&2; exit 1 ;;
esac

export UCX_TLS="${UCX_TLS:-all}"
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-all}"
export VLLM_NIXL_SIDE_CHANNEL_HOST="${VLLM_NIXL_SIDE_CHANNEL_HOST:-127.0.0.1}"
export VLLM_NIXL_SIDE_CHANNEL_PORT="$SIDE_PORT"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/pd_nixl_${ROLE}_${STAMP}.log"

KV_TRANSFER_CONFIG=$(cat <<EOF
{
  "kv_connector": "NixlConnector",
  "kv_role": "${KV_ROLE}",
  "kv_load_failure_policy": "fail"
}
EOF
)

# on (default for this script's A/B) | off
export DSFORGE_PREFIX_CACHING="${DSFORGE_PREFIX_CACHING:-on}"
PREFIX_ARGS=()
if [[ "$DSFORGE_PREFIX_CACHING" == "off" ]]; then
  PREFIX_ARGS+=(--no-enable-prefix-caching)
else
  PREFIX_ARGS+=(--enable-prefix-caching)
fi

echo "[dsforge] NIXL role=$ROLE gpu=$DSFORGE_GPU port=$DSFORGE_PORT kv_role=$KV_ROLE side=$SIDE_PORT prefix=$DSFORGE_PREFIX_CACHING"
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
  "${PREFIX_ARGS[@]}" \
  2>&1 | tee "$LOG"
