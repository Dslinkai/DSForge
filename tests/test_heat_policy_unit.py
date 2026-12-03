#!/usr/bin/env python3
"""CPU-only unit check for HeatCachePolicy eviction order."""

from __future__ import annotations

import os

os.environ["DSFORGE_HEAT_MODE"] = "heat"

import importlib

import thermakv_heat_policy as mod

importlib.reload(mod)
from thermakv_heat_policy import HeatCachePolicy  # noqa: E402
from vllm.v1.kv_offload.base import OffloadKey  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus  # noqa: E402


class _DummyReq:
    def get_offload_key_position(self, key):
        return None

    def get_state(self, typ):
        return None

    def set_state(self, state):
        return None


def main() -> None:
    policy = HeatCachePolicy(cache_capacity=4)
    req = _DummyReq()
    keys = [OffloadKey(bytes([i])) for i in range(4)]
    for i, key in enumerate(keys):
        chunk = ChunkStatus(chunk_id=i)
        chunk.ref_cnt = 0
        policy.insert(key, chunk, req)  # type: ignore[arg-type]

    for _ in range(10):
        policy.touch([keys[0]], req)  # type: ignore[arg-type]
    policy.touch([keys[1]], req)  # type: ignore[arg-type]

    evicted = policy.evict(2, protected=set())
    assert evicted is not None
    evicted_ids = {k[0] for k, _ in evicted}
    assert bytes([0]) not in evicted_ids, evicted_ids
    print("unit_ok", sorted(evicted_ids))


if __name__ == "__main__":
    main()
