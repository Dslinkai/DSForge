# Technical choices

## Kernel

| Choice | Decision |
|--------|----------|
| Engine | **vLLM V1** (patches validated on tag `v0.33.0`) |
| Attention / kernels | Upstream (FlashInfer / vLLM paths) |
| Speculative decoding | Upstream ngram / EAGLE (+ recipe wrappers) |
| PD transfer | Optional NIXL / Mooncake (connectivity recipes) |
| KV offload / sharing | Upstream OffloadingConnector; optional LMCache MP |

## Strategy

- Focus on CUDA + configuration matrix, not multi-vendor backends in this repo.
- Parallelism default (no NVLink assumption): prefer DP replicas and modest TP; treat PD as optional for long-prefill traffic.
- Other engines may be used as benchmarks, not dual-maintained kernels here.

## Optional engine hooks (all default off)

| Knob | Purpose |
|------|---------|
| `DSFORGE_PRIORITY_PREEMPT` | Priority-aware preempt hint |
| `DSFORGE_FRAG_METRIC` / `DSFORGE_KV_DEFRAG` | Fragment metric / logical hash cleanup |
| `DSFORGE_TOKENLEAP_DYNAMIC_K` | Speculative depth schedule helper |
| NIXL `kv_xfer_max_tokens` | Skip oversized remote pulls (recompute locally) |
