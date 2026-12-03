# SPDX-License-Identifier: Apache-2.0
"""ThermaKV Heat-Gated CachePolicy.

Evicts cold chunks first. Each chunk keeps heat=(access_count, recency):
- higher access_count => hotter (kept longer)
- among equal counts, higher recency => hotter

Set DSFORGE_HEAT_MODE=lru to fall back to LRU (A/B escape hatch).
Default DSFORGE_HEAT_MODE=heat.
"""

from __future__ import annotations

import heapq
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

logger = init_logger(__name__)

_HeatScore = tuple[int, int]
_HeapEntry = tuple[_HeatScore, OffloadKey]


@dataclass(slots=True)
class _RequestRank:
    owner: object
    cache_generation: int
    rank: int


def _heat_mode() -> str:
    return os.environ.get("DSFORGE_HEAT_MODE", "heat").strip().lower()


class _HeatCachePolicyImpl(CachePolicy):
    """Heat-gated CPU-tier eviction for ThermaKV."""

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._heat: dict[OffloadKey, _HeatScore] = {}
        self._evictable: set[OffloadKey] = set()
        self._heap: list[_HeapEntry] = []
        self._recency = 0
        self._next_request_rank = 0
        self._cache_generation = 0
        logger.info(
            "HeatCachePolicy loaded (capacity=%s, mode=heat). "
            "Evicts lowest (access_count, recency).",
            cache_capacity,
        )

    def _bump_recency(self) -> int:
        self._recency += 1
        return self._recency

    def _get_request_rank(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_RequestRank)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
        ):
            self._next_request_rank += 1
            state = _RequestRank(self, self._cache_generation, self._next_request_rank)
            req_context.set_state(state)
        return state.rank

    def _touch_one(self, key: OffloadKey) -> bool:
        if key not in self.chunks:
            return False
        access_count, _ = self._heat.get(key, (0, 0))
        self._heat[key] = (access_count + 1, self._bump_recency())
        return key in self._evictable

    def _push_evictable(self, key: OffloadKey) -> None:
        heapq.heappush(self._heap, (self._heat[key], key))

    def _is_current(self, entry: _HeapEntry) -> bool:
        score, key = entry
        return key in self._evictable and self._heat.get(key) == score

    def _maybe_compact_heap(self) -> None:
        if len(self._heap) < max(64, 2 * len(self._evictable)):
            return
        self._heap = [(self._heat[key], key) for key in self._evictable]
        heapq.heapify(self._heap)

    def _update_heap(self, updated_evictable: Sequence[OffloadKey]) -> None:
        if not updated_evictable:
            return
        if len(updated_evictable) >= max(64, len(self._evictable) // 4):
            self._heap = [(self._heat[key], key) for key in self._evictable]
            heapq.heapify(self._heap)
        else:
            for key in updated_evictable:
                self._push_evictable(key)
            self._maybe_compact_heap()

    def _heat_keys(self, keys: Iterable[OffloadKey]) -> None:
        updated = [key for key in keys if self._touch_one(key)]
        self._update_heap(updated)

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        del req_context
        self.chunks[key] = chunk
        self._heat[key] = (1, self._bump_recency())
        if chunk.ref_cnt == 0:
            self._evictable.add(key)
            self._push_evictable(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self._heat.pop(key, None)
        self._evictable.discard(key)

    @override
    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        del req_context
        self._heat_keys(reversed(list(keys)))

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        _ = self._get_request_rank(req_context)
        updated = [key for key in keys if self._touch_one(key)]
        self._update_heap(updated)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        ordered = order_request_keys(key_groups, req_context)
        self._heat_keys(reversed(ordered))

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._heat.clear()
        self._evictable.clear()
        self._heap.clear()
        self._recency = 0
        self._next_request_rank = 0
        self._cache_generation += 1

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []

        selected: list[tuple[_HeapEntry, ChunkStatus]] = []
        selected_keys: set[OffloadKey] = set()
        deferred: list[_HeapEntry] = []
        while self._heap and len(selected) < n:
            entry = heapq.heappop(self._heap)
            if not self._is_current(entry):
                continue
            key = entry[1]
            if key in selected_keys:
                continue
            if key in protected:
                deferred.append(entry)
                continue
            chunk = self.chunks[key]
            assert chunk.ref_cnt == 0
            selected.append((entry, chunk))
            selected_keys.add(key)

        if len(selected) < n:
            for entry, _ in selected:
                heapq.heappush(self._heap, entry)
            for entry in deferred:
                heapq.heappush(self._heap, entry)
            return None

        for entry in deferred:
            heapq.heappush(self._heap, entry)

        candidates: list[tuple[OffloadKey, ChunkStatus]] = []
        for entry, chunk in selected:
            key = entry[1]
            self._evictable.remove(key)
            del self.chunks[key]
            del self._heat[key]
            candidates.append((key, chunk))
        self._maybe_compact_heap()
        return candidates

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        self._evictable.add(key)
        self._push_evictable(key)
        self._maybe_compact_heap()

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.remove(key)


class _HeatCachePolicyLRU(LRUCachePolicy):
    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        logger.info(
            "HeatCachePolicy loaded (capacity=%s, mode=lru stub).",
            cache_capacity,
        )


# Factory imports class name `HeatCachePolicy` from this module.
if _heat_mode() in {"lru", "stub", "alias"}:
    HeatCachePolicy = _HeatCachePolicyLRU  # noqa: N816
else:
    HeatCachePolicy = _HeatCachePolicyImpl  # noqa: N816
