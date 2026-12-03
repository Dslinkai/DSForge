# Configuration freeze (lab)

Validated working defaults for the public recipes:

| Item | Default | Notes |
|------|---------|-------|
| Prefix caching | on (B0/B3) | Keep on for fair baselines |
| KV offload + FS | off in B0; on in B3 | B3 needs warm FS for short-tail wins |
| `sync_load_budget_bytes` | `0` | Non-zero not validated as a win |
| `long_prefill_token_threshold` | `0` | Cap at 1024 not validated |
| Heat eviction plugin | optional only | Not a proven default |
| EPLB | off | Opt-in only |
| Speculative decoding | off unless recipe sets it | ngram for copy; EAGLE needs draft weights |
| Engine optional hooks | off | See tech-choices.md |

Pin the upstream tag when reproducing patches: **vLLM `v0.33.0`**.
