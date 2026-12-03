# Lab scorecard (public summary)

Baselines used in development: vLLM `v0.33.0`, dense chat model class **Qwen2.5-14B-Instruct**, single-node GPU lab.

Numbers below are **workload-specific**. They are not a promise of fleet daily-token multipliers.

## Measured (positive)

| Capability | Approx. effect | When it helps |
|------------|----------------|---------------|
| ngram K=5 | ~3× throughput | Highly repetitive / copy prompts |
| ngram dynamic K | ~1.3× vs fixed K | High concurrency while ngram is enabled |
| Warm FS offload (B3) | Short-tail P90 large drop | Mixed long/short traffic **after** FS is warm |
| LMCache MP first-touch | ~1.7–1.8× first P90 | Cold instance hitting shared long prefixes (large L1) |
| EAGLE-3 (K=3) | ~1.46–1.47× | Short decode with a matching draft model |
| KV cache FP8 | ~1.8–1.9× KV capacity | Optional capacity expansion |
| HTTP recipe router | Up to ~2× per-GPU vs naive RR on synthetic mixes | Only with the documented recipe stack |

## Connectivity only (not default capacity wins)

- Prefill/Decode via NIXL / Mooncake: link works; not the default single-node capacity lever on the 14B baseline above.

## Explicitly not claimed / failed gates

| Claim | Status |
|-------|--------|
| Fleet / daily token output already ×1.5–2.5 | **Not measured** as a true daily KPI |
| Heat eviction better than LRU by default | **Not proven** |
| Default EPLB / expert rebalance | **Slower** on tested loads |
| Empty FS directory gives B3 short-tail wins | **False** — needs warm cache |
| Engine dynamic speculative K | **Did not clear** production gate |
| Long-context decode +70–120% from B3 alone | **Not observed** |

## Default posture

- Short chat → `serve_b0.sh`
- Mixed long/short short-tail → `serve_b3.sh` with a **warm** FS root
- Repetitive prompts → ngram recipes; ordinary chat keeps ngram off
- Optional engine env hooks stay **off** unless you opt in
