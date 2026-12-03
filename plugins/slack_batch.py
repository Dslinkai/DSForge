#!/usr/bin/env python3
"""DSForge SlackBatch L3 stub (default OFF).

Yield tiers:
  0 NORMAL     — no yield; admit all classes
  1 SOFT       — suppress offline admit (proxy returns 503)
  2 COLD_KV    — same as SOFT + log placeholder for cold-KV offload
  3 CHECKPOINT — same as SOFT + log placeholder for checkpoint yield

No external control-plane coupling. State is a JSON file + optional
in-process singleton.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any


class YieldTier(IntEnum):
    NORMAL = 0
    SOFT = 1
    COLD_KV = 2
    CHECKPOINT = 3


DEFAULT_STATE_PATH = os.environ.get(
    "DSFORGE_SLACK_STATE",
    "/tmp/dsforge_slack_state.json",
)


@dataclass
class SlackMetrics:
    tier: int = int(YieldTier.NORMAL)
    enabled: bool = False
    # Rough headroom proxy: higher = more slack (less pressure).
    slack_score: float = 1.0
    waiting_online: int = 0
    waiting_offline: int = 0
    online_admitted: int = 0
    offline_admitted: int = 0
    offline_rejected: int = 0
    last_inject_ts: float = 0.0
    last_inject_reason: str = ""
    notes: list[str] = field(default_factory=list)
    updated_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_lock = threading.Lock()
_metrics = SlackMetrics()


def _enabled() -> bool:
    return os.environ.get("DSFORGE_SLACK_ENABLE", "0") == "1"


def reset_for_tests() -> None:
    global _metrics
    with _lock:
        _metrics = SlackMetrics(enabled=_enabled())


def get_metrics() -> SlackMetrics:
    with _lock:
        m = SlackMetrics(**_metrics.to_dict())
        m.enabled = _enabled()
        return m


def compute_slack_score(
    waiting_online: int,
    waiting_offline: int,
    *,
    online_slo_budget: int = 8,
) -> float:
    """Simple [0, 1] headroom: 1 = idle, 0 = online queue saturated."""
    pressure = waiting_online / max(1, online_slo_budget)
    # Offline waiting does not consume online slack directly.
    score = max(0.0, min(1.0, 1.0 - pressure))
    _ = waiting_offline
    return score


def update_queue_pressure(waiting_online: int, waiting_offline: int) -> SlackMetrics:
    with _lock:
        _metrics.enabled = _enabled()
        _metrics.waiting_online = waiting_online
        _metrics.waiting_offline = waiting_offline
        _metrics.slack_score = compute_slack_score(waiting_online, waiting_offline)
        _metrics.updated_ts = time.time()
        return SlackMetrics(**_metrics.to_dict())


def record_admit(cls: str) -> None:
    with _lock:
        if cls == "online":
            _metrics.online_admitted += 1
        elif cls == "offline":
            _metrics.offline_admitted += 1
        _metrics.updated_ts = time.time()


def record_reject_offline() -> None:
    with _lock:
        _metrics.offline_rejected += 1
        _metrics.updated_ts = time.time()


def set_tier(tier: int | YieldTier, reason: str = "inject") -> SlackMetrics:
    t = YieldTier(int(tier))
    with _lock:
        if not _enabled() and t != YieldTier.NORMAL:
            # Hard guard: when disabled, ignore raise (stay NORMAL).
            _metrics.notes.append(f"ignored_tier={int(t)} reason=disabled")
            _metrics.updated_ts = time.time()
            return SlackMetrics(**_metrics.to_dict())
        _metrics.tier = int(t)
        _metrics.enabled = _enabled()
        _metrics.last_inject_ts = time.time()
        _metrics.last_inject_reason = reason
        note = {
            YieldTier.NORMAL: "tier0_normal",
            YieldTier.SOFT: "tier1_suppress_offline",
            YieldTier.COLD_KV: "tier2_cold_kv_placeholder",
            YieldTier.CHECKPOINT: "tier3_checkpoint_placeholder",
        }[t]
        _metrics.notes.append(note)
        if len(_metrics.notes) > 32:
            _metrics.notes = _metrics.notes[-32:]
        _metrics.updated_ts = time.time()
        out = SlackMetrics(**_metrics.to_dict())
    save_state(DEFAULT_STATE_PATH)
    return out


def should_admit(cls: str, tier: int | None = None) -> bool:
    """Return False only for offline when tier >= SOFT and enabled."""
    if cls != "offline":
        return True
    if not _enabled():
        return True
    t = get_metrics().tier if tier is None else int(tier)
    return t < int(YieldTier.SOFT)


def save_state(path: str | Path | None = None) -> Path:
    p = Path(path or DEFAULT_STATE_PATH)
    m = get_metrics()
    p.write_text(json.dumps(m.to_dict(), indent=2), encoding="utf-8")
    return p


def load_state(path: str | Path | None = None) -> SlackMetrics:
    p = Path(path or DEFAULT_STATE_PATH)
    if not p.is_file():
        return get_metrics()
    data = json.loads(p.read_text(encoding="utf-8"))
    with _lock:
        for k, v in data.items():
            if hasattr(_metrics, k):
                setattr(_metrics, k, v)
        _metrics.enabled = _enabled()
        return SlackMetrics(**_metrics.to_dict())
