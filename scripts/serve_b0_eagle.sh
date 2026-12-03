#!/usr/bin/env bash
# B0 + EAGLE/EAGLE3 draft (TokenLeap line A).
# Does NOT modify the target model directory. Draft must live under a separate path.
# Protocol: wc/experiments/2026-11-26-eagle-tokenleap.md
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

# Separate draft dir only — never point this at the base Instruct tree to "patch" it.
export DSFORGE_EAGLE_DRAFT="${DSFORGE_EAGLE_DRAFT:-${DSFORGE_EAGLE_DRAFT:-}}"
export DSFORGE_EAGLE_METHOD="${DSFORGE_EAGLE_METHOD:-eagle3}"
# Default K=3 from 2026-11-26 sweep (≈1.46× B0 chat; K=5≈1.31×, K=7≈1.25×).
export DSFORGE_EAGLE_NUM_SPEC="${DSFORGE_EAGLE_NUM_SPEC:-3}"
export DSFORGE_EAGLE_DRAFT_TP="${DSFORGE_EAGLE_DRAFT_TP:-1}"

if [[ ! -d "$DSFORGE_EAGLE_DRAFT" ]]; then
  echo "[dsforge] EAGLE draft missing: $DSFORGE_EAGLE_DRAFT" >&2
  echo "[dsforge] Place weights under models/drafts/ (do not alter Qwen2.5-14B-Instruct)." >&2
  echo "[dsforge] See wc/experiments/2026-11-26-eagle-tokenleap.md" >&2
  exit 2
fi
if [[ ! -f "$DSFORGE_EAGLE_DRAFT/config.json" ]]; then
  echo "[dsforge] EAGLE draft has no config.json: $DSFORGE_EAGLE_DRAFT" >&2
  exit 2
fi

# Refuse accidental overwrite targets
case "$DSFORGE_EAGLE_DRAFT" in
  */Qwen2.5-14B-Instruct|*/Qwen2.5-14B-Instruct/)
    echo "[dsforge] refusing to use base Instruct path as draft" >&2
    exit 2
    ;;
esac

export DSFORGE_SPECULATIVE_CONFIG
DSFORGE_SPECULATIVE_CONFIG="$(python - <<PY
import json, os
print(json.dumps({
    "method": os.environ["DSFORGE_EAGLE_METHOD"],
    "model": os.environ["DSFORGE_EAGLE_DRAFT"],
    "num_speculative_tokens": int(os.environ["DSFORGE_EAGLE_NUM_SPEC"]),
    "draft_tensor_parallel_size": int(os.environ["DSFORGE_EAGLE_DRAFT_TP"]),
}, separators=(",", ":")))
PY
)"

echo "[dsforge] EAGLE method=$DSFORGE_EAGLE_METHOD draft=$DSFORGE_EAGLE_DRAFT num_spec=$DSFORGE_EAGLE_NUM_SPEC"
exec bash "$SCRIPT_DIR/serve_b0.sh"
