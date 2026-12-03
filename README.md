# DSForge

**DSForge** is a thin, measurable optimization layer on top of [vLLM](https://github.com/vllm-project/vllm): out-of-tree plugins, small engine hooks (default **off**), serve/bench recipes, and experiment-backed docs.

It is **not** a from-scratch inference engine. Upstream vLLM remains the execution kernel.

> Lab status: configuration + thin patches with paired A/B evidence. See [`docs/experiments/scorecard.md`](docs/experiments/scorecard.md). Do **not** treat design-target fleet multipliers as measured results.

## Repository layout

| Path | Contents |
|------|----------|
| `runtime/patches/` | Unified diff against **vLLM `v0.33.0`** |
| `runtime/overlay/` | New files to copy into a vLLM tree |
| `plugins/` | Out-of-tree plugins (`HeatCachePolicy`, SlackBatch stub) |
| `scripts/` | Portable serve / bench / router helpers |
| `configs/examples/` | Example env knobs |
| `docs/` | English architecture, getting started, scorecard |
| `tests/` | Unit tests for plugins / readiness helpers |

## Intentionally excluded

- Commercial / business plan materials
- Internal facility or datacenter build plans
- Internal product-roadmap and patent-mapping essays
- Full upstream vLLM tree, local conda envs, KV caches, raw bench dumps

## Quick start

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm && git checkout v0.33.0
# install into your venv

export DSFORGE_VLLM_ROOT=/path/to/vllm
/path/to/DSForge/runtime/apply.sh

export DSFORGE_MODEL=Qwen/Qwen2.5-14B-Instruct
export DSFORGE_GPU=0
/path/to/DSForge/scripts/serve_b0.sh
```

Optional engine hooks stay **off** unless set:

| Env | Meaning | Default |
|-----|---------|---------|
| `DSFORGE_PRIORITY_PREEMPT` | Priority-aware preempt hint | `0` |
| `DSFORGE_FRAG_METRIC` | KV fragment metric logging | `0` |
| `DSFORGE_KV_DEFRAG` | Clear cached-free hash (logical) | `0` |
| `DSFORGE_TOKENLEAP_DYNAMIC_K` | Engine-side dynamic speculative K | `0` |

## Docs

1. [`docs/architecture/overview.md`](docs/architecture/overview.md)
2. [`docs/architecture/tech-choices.md`](docs/architecture/tech-choices.md)
3. [`docs/roadmap/getting-started.md`](docs/roadmap/getting-started.md)
4. [`docs/experiments/scorecard.md`](docs/experiments/scorecard.md)

## License

Apache License 2.0. See [`LICENSE`](LICENSE) and [`THIRD_PARTY.md`](THIRD_PARTY.md).
