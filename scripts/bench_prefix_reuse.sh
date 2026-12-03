#!/usr/bin/env bash
# Long shared-prefix workload: better for showing KV offload / prefix cache gains.
# Uses random dataset with long input; run twice back-to-back to warm then measure.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NUM_PROMPTS="${NUM_PROMPTS:-100}"
export MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
export INPUT_LEN="${INPUT_LEN:-8192}"
export OUTPUT_LEN="${OUTPUT_LEN:-64}"
export REQUEST_RATE="${REQUEST_RATE:-inf}"
export DATASET_NAME=random

LABEL_WARM="${1:-prefix_warm}"
LABEL_MEAS="${2:-prefix_meas}"

echo "[dsforge] warm pass ($LABEL_WARM) input_len=$INPUT_LEN"
bash "$SCRIPT_DIR/bench_serving.sh" "$LABEL_WARM"

echo "[dsforge] measure pass ($LABEL_MEAS)"
bash "$SCRIPT_DIR/bench_serving.sh" "$LABEL_MEAS"
