#!/usr/bin/env bash
# Standalone LMCache MP L1 server for DSForge D-02 paths (F1b first-touch / F2 meas-after-evict).
#
# Capacity (evidence):
#   - L1=5 GiB: under pressure, shared cache can be evicted by distractors; first-touch/meas gains go to zero
#   - L1=40 GiB: G1b ≈1.67× first-touch；F2b ≈1.63× meas after GPU eviction
# Default L1=40. Override: DSFORGE_MP_L1_GB=5 bash ...
#
# CUDA_VISIBLE_DEVICES must include every client GPU that will register
# (F1: parent shell leaking a single GPU breaks the other client).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=4,5 bash wc/scripts/serve_lmcache_mp_server.sh
#   DSFORGE_MP_L1_GB=40 DSFORGE_MP_PORT=5555 bash wc/scripts/serve_lmcache_mp_server.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

export LMCACHE_DISABLE_BANNER="${LMCACHE_DISABLE_BANNER:-1}"
L1_GB="${DSFORGE_MP_L1_GB:-40}"
MP_PORT="${DSFORGE_MP_PORT:-5555}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$DSFORGE_LOG_DIR/lmcache_mp_server_${STAMP}.log"
mkdir -p "$DSFORGE_LOG_DIR"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "[dsforge] WARN: CUDA_VISIBLE_DEVICES unset; set to all client GPUs before start" >&2
fi

echo "[dsforge] LMCache MP server L1=${L1_GB}GiB port=${MP_PORT} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-(all)}"
echo "[dsforge] log -> $LOG"
echo "[dsforge] clients: bash wc/scripts/serve_lmcache_mp.sh"

exec lmcache server \
  --host 127.0.0.1 \
  --port "$MP_PORT" \
  --l1-size-gb "$L1_GB" \
  --eviction-policy LRU \
  2>&1 | tee "$LOG"
