# Architecture overview

DSForge is a **thin distribution layer** on top of [vLLM](https://github.com/vllm-project/vllm). Upstream vLLM remains the execution kernel (continuous batching, PagedAttention, OpenAI-compatible API).

## Design principles

1. Prefer configuration and connectors over forking the scheduler.
2. Prefer out-of-tree plugins over deep in-tree rewrites.
3. Every new behavior is **default off**, measurable, and reversible.
4. Do not claim fleet-wide capacity multipliers without a reproducible protocol.

## Logical stack

```text
OpenAI-compatible clients
        │
 DSForge recipes / scripts / optional router
        │
 vLLM V1 (+ optional DSForge patches / overlay)
        │
 Optional connectors: Offloading / LMCache / NIXL / Mooncake
```

## What DSForge adds

| Layer | Contents |
|-------|----------|
| Recipes | `scripts/serve_*.sh`, `configs/examples/` |
| Plugins | Heat eviction policy (optional), SlackBatch L3 stub |
| Engine hooks | Small default-off patches against vLLM `v0.33.0` |
| Overlay files | FS readiness / presets, MP lookup stats, TokenLeap policy helper |

## Explicit non-goals (this repository)

- Rewriting PagedAttention / the core scheduler from scratch
- Shipping a separate control-plane / billing / multi-cluster orchestrator
- Publishing commercial business plans or facility designs
