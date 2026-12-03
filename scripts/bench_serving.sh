#!/usr/bin/env bash
# Client-side serving benchmark. Does not need CUDA_VISIBLE_DEVICES.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

LABEL="${1:-run}"
NUM_PROMPTS="${NUM_PROMPTS:-200}"
REQUEST_RATE="${REQUEST_RATE:-inf}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
INPUT_LEN="${INPUT_LEN:-2048}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
DATASET_NAME="${DATASET_NAME:-random}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$DSFORGE_RESULT_DIR/${LABEL}_${STAMP}"

echo "[dsforge] bench label=$LABEL -> $OUT"
echo "[dsforge] waiting for http://$DSFORGE_HOST:$DSFORGE_PORT/health ..."

for i in $(seq 1 120); do
  if curl -sf "http://$DSFORGE_HOST:$DSFORGE_PORT/health" >/dev/null; then
    echo "[dsforge] server healthy after ${i}s"
    break
  fi
  if [[ "$i" -eq 120 ]]; then
    echo "[dsforge] ERROR: server not healthy on port $DSFORGE_PORT" >&2
    exit 1
  fi
  sleep 5
done

# Prefer CLI; fall back to module path.
BENCH_CMD=(vllm bench serve)
if ! command -v vllm >/dev/null 2>&1; then
  BENCH_CMD=(python -m vllm.entrypoints.cli.main bench serve)
fi

"${BENCH_CMD[@]}" \
  --backend vllm \
  --base-url "http://$DSFORGE_HOST:$DSFORGE_PORT" \
  --model "$DSFORGE_MODEL" \
  --dataset-name "$DATASET_NAME" \
  --num-prompts "$NUM_PROMPTS" \
  --request-rate "$REQUEST_RATE" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --random-input-len "$INPUT_LEN" \
  --random-output-len "$OUTPUT_LEN" \
  --save-result \
  --result-dir "$DSFORGE_RESULT_DIR" \
  --result-filename "${LABEL}_${STAMP}.json" \
  2>&1 | tee "${OUT}.log"

echo "[dsforge] done. results under $DSFORGE_RESULT_DIR"
