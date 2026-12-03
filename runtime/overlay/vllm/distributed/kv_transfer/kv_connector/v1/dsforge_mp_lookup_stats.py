# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSForge thin counters for LMCache MP lookup (GPU miss → external hit).

Logged under the stable tag ``DSForgeMPLookup`` so experiments can ``rg`` serve logs.
Does not change eviction or load semantics.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from vllm.logger import init_logger

logger = init_logger(__name__)

# Stable names for docs / rg (ThermaKV T2 style).
METRIC_LOOKUP_QUERIES = "dsforge_mp_lookup_queries"
METRIC_GPU_MISS_EXT_HIT_EVENTS = "dsforge_mp_gpu_miss_external_hit_events"
METRIC_GPU_MISS_EXT_HIT_TOKENS = "dsforge_mp_gpu_miss_external_hit_tokens"
METRIC_EXT_COVERED_BY_GPU = "dsforge_mp_external_covered_by_gpu"
METRIC_EXT_MISS = "dsforge_mp_external_miss"


@dataclass
class DSForgeMPLookupStats:
    lookup_queries: int = 0
    gpu_miss_external_hit_events: int = 0
    gpu_miss_external_hit_tokens: int = 0
    external_covered_by_gpu: int = 0
    external_miss: int = 0
    _seen: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _log_every: int = 12
    _announced: bool = False

    def announce(self) -> None:
        with self._lock:
            if self._announced:
                return
            self._announced = True
        logger.info(
            "DSForgeMPLookup metrics: %s %s %s %s %s",
            METRIC_LOOKUP_QUERIES,
            METRIC_GPU_MISS_EXT_HIT_EVENTS,
            METRIC_GPU_MISS_EXT_HIT_TOKENS,
            METRIC_EXT_COVERED_BY_GPU,
            METRIC_EXT_MISS,
        )

    def record(
        self,
        request_id: str,
        *,
        num_computed_tokens: int,
        external_tokens: int,
        need_to_load: int,
    ) -> None:
        """Record the first definitive lookup result per request_id."""
        with self._lock:
            if request_id in self._seen:
                return
            self._seen.add(request_id)
            self.lookup_queries += 1
            if external_tokens <= 0:
                self.external_miss += 1
            elif need_to_load > 0:
                self.gpu_miss_external_hit_events += 1
                self.gpu_miss_external_hit_tokens += int(need_to_load)
            else:
                self.external_covered_by_gpu += 1
            should_log = self.lookup_queries % self._log_every == 0
            snap = (
                self.lookup_queries,
                self.gpu_miss_external_hit_events,
                self.gpu_miss_external_hit_tokens,
                self.external_covered_by_gpu,
                self.external_miss,
            )
        if should_log:
            self._log_snapshot(snap)

    def dump(self, reason: str = "dump") -> None:
        with self._lock:
            snap = (
                self.lookup_queries,
                self.gpu_miss_external_hit_events,
                self.gpu_miss_external_hit_tokens,
                self.external_covered_by_gpu,
                self.external_miss,
            )
        self._log_snapshot(snap, reason=reason)

    @staticmethod
    def _log_snapshot(
        snap: tuple[int, int, int, int, int], reason: str = "interval"
    ) -> None:
        q, hit_e, hit_t, covered, miss = snap
        logger.info(
            "DSForgeMPLookup %s: lookup_queries=%d "
            "gpu_miss_external_hit_events=%d gpu_miss_external_hit_tokens=%d "
            "external_covered_by_gpu=%d external_miss=%d",
            reason,
            q,
            hit_e,
            hit_t,
            covered,
            miss,
        )


_STATS = DSForgeMPLookupStats()


def get_dsforge_mp_lookup_stats() -> DSForgeMPLookupStats:
    return _STATS
