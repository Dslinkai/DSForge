# Serve and benchmark scripts

Shared environment: `env.sh`.

## Pick a recipe by workload

| Workload | Script | Notes |
|----------|--------|-------|
| Default short chat | `serve_b0.sh` | Prefix cache, no offload |
| Mixed long/short, short-tail focus | `serve_b3.sh` | Offload + LRU + FS (warm FS required) |
| Repetitive / copy prompts | `serve_b0_ngram_copy.sh` | ngram K=5 |
| High concurrency with ngram already on | `serve_b0_ngram_dyn.sh` | Shrinks K to 0 at batch size ≥ 9 |
| Heat A/B (not default) | `serve_b3_heat.sh` | Benefit not proven |
| NIXL 1P1D | `serve_pd_nixl.sh` | Connectivity; not a single-request speedup |
| MoE + EPLB | `serve_moe_eplb.sh` | Off unless `DSFORGE_ENABLE_EPLB=1` |
| EAGLE | `serve_b0_eagle.sh` | Requires `DSFORGE_EAGLE_DRAFT` |

## Helpers

| Script | Role |
|--------|------|
| `env.sh` | GPU / port / model / venv |
| `bench_serving.sh` / `bench_prefix_reuse.sh` | Generic serving benches |
| `bench_long_short.py` | Mixed long/short (short-tail metric) |
| `run_b0_b3_paired.sh` | Paired cold-start B0 vs B3 |
| `run_b3_fs_paired.sh` | FS on/off ablation |
| `tokenleap_router.py` / `slack_proxy.py` | Optional HTTP helpers |

## Notes

- B3 typically needs `/dev/shm` ≥ 10 GiB.
- For mixed long/short, prefer `DSFORGE_MAX_MODEL_LEN≈18432`.
- Only use idle GPUs you are allowed to occupy.
