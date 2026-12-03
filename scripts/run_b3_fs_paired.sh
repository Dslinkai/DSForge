#!/usr/bin/env bash
# Five-pair: B3 10GiB CPU noFS vs +FS. Protocol: 2026-11-23-b3-fs-paired.md
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DSFORGE_GPU="${DSFORGE_GPU:-6}"
export DSFORGE_PORT="${DSFORGE_PORT:-8016}"
export DSFORGE_MAX_MODEL_LEN="${DSFORGE_MAX_MODEL_LEN:-18432}"
export DSFORGE_LONG_PREFILL_THRESHOLD=0
export DSFORGE_SYNC_LOAD_BUDGET_BYTES=0
export DSFORGE_CPU_OFFLOAD_BYTES="${DSFORGE_CPU_OFFLOAD_BYTES:-10737418240}"
export DSFORGE_SPECULATIVE_CONFIG=""

# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

MODEL="$DSFORGE_MODEL"
HOST="$DSFORGE_HOST"
PORT="$DSFORGE_PORT"
RESULT_DIR="$DSFORGE_RESULT_DIR"
LOG_DIR="$DSFORGE_LOG_DIR"
PAIRS="${PAIRS:-5}"

wait_ready() {
  local i
  for i in $(seq 1 180); do
    if curl -sf "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "[dsforge] timeout waiting for http://${HOST}:${PORT}/v1/models" >&2
  return 1
}

cleanup_offload_mmaps() {
  local f owner me deleted=0
  me="$(id -un)"
  shopt -s nullglob
  for f in /dev/shm/vllm_offload_*.mmap; do
    owner="$(stat -c %U "$f" 2>/dev/null || true)"
    [[ "$owner" == "$me" ]] || continue
    if fuser "$f" >/dev/null 2>&1; then
      continue
    fi
    rm -f "$f" && deleted=$((deleted + 1)) || true
  done
  shopt -u nullglob
  if [[ "$deleted" -gt 0 ]]; then
    echo "[dsforge] cleanup_offload_mmaps: removed $deleted; $(df -h /dev/shm | tail -1)" >&2
  fi
}

stop_serve() {
  pkill -f "vllm serve ${MODEL}" 2>/dev/null || true
  pkill -f "wc/scripts/serve_b3.sh" 2>/dev/null || true
  sleep 2
  local pids
  pids=$(ss -ltnp 2>/dev/null | grep ":${PORT}" | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u || true)
  if [[ -n "${pids:-}" ]]; then
    kill $pids 2>/dev/null || true
    sleep 2
    kill -9 $pids 2>/dev/null || true
  fi
  local g="$DSFORGE_GPU" used i
  for i in $(seq 1 30); do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 99999)
    if [[ "${used:-99999}" -lt 800 ]]; then
      break
    fi
    sleep 2
  done
  cleanup_offload_mmaps
}

start_b3_fs() {
  local enable_fs="$1"
  stop_serve
  export DSFORGE_OFFLOAD_ENABLE_FS="$enable_fs"
  nohup bash "$SCRIPT_DIR/serve_b3.sh" >"$LOG_DIR/b3fs_launch_fs${enable_fs}.log" 2>&1 &
  echo $! >"$LOG_DIR/b3fs_serve.pid"
  wait_ready
}

run_bench() {
  local label="$1" out="$2"
  python3 "$SCRIPT_DIR/bench_long_short.py" \
    --base-url "http://${HOST}:${PORT}" \
    --model "$MODEL" \
    --label "$label" \
    --out "$out"
}

echo "[dsforge] B3 FS paired GPU=$DSFORGE_GPU port=$PORT cpu=$DSFORGE_CPU_OFFLOAD_BYTES"
df -h /dev/shm | tail -1
nvidia-smi -i "$DSFORGE_GPU" --query-gpu=index,memory.used,memory.total --format=csv

used0=$(nvidia-smi -i "$DSFORGE_GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [[ "${used0:-99999}" -gt 800 ]]; then
  echo "[dsforge] GPU $DSFORGE_GPU not free (${used0} MiB); abort" >&2
  exit 1
fi

for p in $(seq 1 "$PAIRS"); do
  echo "======== PAIR $p / $PAIRS : noFS ========"
  start_b3_fs 0
  run_bench "b3fs_p${p}_nofs" "$RESULT_DIR/b3fs_p${p}_nofs.json"

  echo "======== PAIR $p / $PAIRS : FS ========"
  start_b3_fs 1
  run_bench "b3fs_p${p}_fs" "$RESULT_DIR/b3fs_p${p}_fs.json"
done

stop_serve
echo "[dsforge] done."
df -h /dev/shm | tail -1
nvidia-smi -i "$DSFORGE_GPU" --query-gpu=index,memory.used,memory.total --format=csv
