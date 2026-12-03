# Contributing

1. Prefer configuration / connectors over core forks.
2. Every behavioral change needs a default-**off** switch and a short experiment note under `docs/experiments/`.
3. Do not claim fleet-wide capacity multipliers without a reproducible protocol and paired runs.
4. Keep absolute lab paths out of scripts; use `DSFORGE_*` env vars.
5. When touching `runtime/patches/`, regenerate against a clean `v0.33.0` tree and update `THIRD_PARTY.md` if dependencies change.
