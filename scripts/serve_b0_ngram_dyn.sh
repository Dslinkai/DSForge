#!/usr/bin/env bash
# B0 plus ngram that drops K to 0 once concurrency is 9 or higher.
# Use only when ngram is already wanted and concurrency will exceed 8.
# Ordinary chat stays on serve_b0.sh. See 2026-11-16-ngram-dyn-paired.md.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DSFORGE_SPECULATIVE_CONFIG='{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4,"num_speculative_tokens_per_batch_size":[[1,8,5],[9,128,0]]}'
exec bash "$SCRIPT_DIR/serve_b0.sh"
