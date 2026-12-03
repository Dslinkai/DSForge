#!/usr/bin/env bash
set -euo pipefail
PORT="${DSFORGE_PORT:-8014}"
HOST="${DSFORGE_HOST:-127.0.0.1}"
MAX="${1:-180}"
for i in $(seq 1 "$MAX"); do
  if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
    echo "healthy after ${i}s"
    exit 0
  fi
  sleep 1
done
echo "FAIL: not healthy after ${MAX}s" >&2
exit 1
