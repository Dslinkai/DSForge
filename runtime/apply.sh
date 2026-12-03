#!/usr/bin/env bash
# Apply DSForge overlay + patch onto a vLLM checkout (tag v0.33.0).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VLLM_ROOT="${DSFORGE_VLLM_ROOT:-${1:-}}"

if [[ -z "$VLLM_ROOT" ]]; then
  echo "Usage: DSFORGE_VLLM_ROOT=/path/to/vllm $0"
  echo "   or: $0 /path/to/vllm"
  exit 1
fi

if [[ ! -d "$VLLM_ROOT/vllm" ]]; then
  echo "error: $VLLM_ROOT does not look like a vLLM source tree (missing vllm/)"
  exit 1
fi

echo "[dsforge] target vLLM: $VLLM_ROOT"

# 1) Overlay new files
echo "[dsforge] copying overlay…"
cp -a "$REPO_ROOT/runtime/overlay/." "$VLLM_ROOT/"

# 2) Apply unified patch
PATCH="$REPO_ROOT/runtime/patches/0001-dsforge-thin-engine-hooks.patch"
echo "[dsforge] applying $PATCH …"
if git -C "$VLLM_ROOT" apply --check "$PATCH" 2>/dev/null; then
  git -C "$VLLM_ROOT" apply "$PATCH"
elif patch -d "$VLLM_ROOT" -p1 --dry-run < "$PATCH" >/dev/null 2>&1; then
  patch -d "$VLLM_ROOT" -p1 < "$PATCH"
else
  echo "error: patch does not apply cleanly."
  echo "       Ensure the tree is exactly tag v0.33.0 (or re-generate the patch)."
  exit 1
fi

echo "[dsforge] done. Reinstall editable vLLM if needed, e.g.:"
echo "  pip install -e \"$VLLM_ROOT\""
echo "Optional plugins: export PYTHONPATH=$REPO_ROOT/plugins:\$PYTHONPATH"
