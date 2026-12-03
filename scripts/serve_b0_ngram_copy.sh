#!/usr/bin/env bash
# B0 plus ngram K=5. Use only when the workload repeats the prompt.
# Chat workloads stay on serve_b0.sh (speculative off). See 2026-11-13-ngram-paired.md
# and 2026-11-16-ngram-chat-paired.md.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DSFORGE_SPECULATIVE_CONFIG='{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4}'
exec bash "$SCRIPT_DIR/serve_b0.sh"
