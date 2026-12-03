# Open-source packaging manifest

## Included

| Asset | Notes |
|-------|-------|
| `runtime/patches/` | Diff vs vLLM `v0.33.0` |
| `runtime/overlay/` | New engine helper files |
| `plugins/` | Optional out-of-tree policies |
| `scripts/` | Serve / bench recipes (English) |
| `configs/examples/` | Env examples |
| `docs/**` | Public English docs only |
| `tests/` | Unit tests |

## Excluded

| Asset | Reason |
|-------|--------|
| Business / BP decks | Confidential |
| Datacenter build plans | Internal |
| Chinese internal planning / patent essays | Internal + language policy |
| Full vLLM tree, envs, caches, raw logs | Local artifacts |

## Language policy

Public tree is **English only**.
