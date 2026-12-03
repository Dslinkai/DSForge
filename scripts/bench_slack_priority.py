#!/usr/bin/env python3
"""Online short vs offline long contention bench for SlackBatch / priority policy."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass, field

import aiohttp


def _pad(n_chars: int, i: int) -> str:
    head = f"OFFLINE_DOC_{i}\n"
    filler = (" lorem ipsum dolor sit amet " * 80).strip()
    out = head
    while len(out) < n_chars:
        out += "\n" + filler
    return out[:n_chars] + f"\nSummarize in one sentence #{i}."


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx] * 1000.0


@dataclass
class Bucket:
    ok: int = 0
    fail: int = 0
    status: list[int] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)


async def one(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    priority: int,
    cls: str,
    sem: asyncio.Semaphore,
    bucket: Bucket,
) -> None:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
        "priority": priority,
        "dsforge_class": cls,
    }
    headers = {"X-DSForge-Class": cls, "Content-Type": "application/json"}
    async with sem:
        t0 = time.perf_counter()
        try:
            async with session.post(
                url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=1800)
            ) as resp:
                await resp.read()
                bucket.status.append(resp.status)
                if resp.status == 200:
                    bucket.ok += 1
                    bucket.latencies.append(time.perf_counter() - t0)
                else:
                    bucket.fail += 1
        except Exception:
            bucket.fail += 1


async def run(args: argparse.Namespace) -> dict:
    base = args.base_url.rstrip("/")
    url = base + "/v1/completions"
    online = Bucket()
    offline = Bucket()
    offline_prompts = [_pad(args.offline_chars, i) for i in range(args.num_offline)]
    online_prompts = [
        f"Q{i}: Reply with one word: ok."
        for i in range(args.num_online)
    ]

    sem_off = asyncio.Semaphore(args.offline_concurrency)
    sem_on = asyncio.Semaphore(args.online_concurrency)

    async with aiohttp.ClientSession() as session:
        # Start offline first to create contention.
        off_tasks = [
            asyncio.create_task(
                one(
                    session,
                    url,
                    args.model,
                    p,
                    args.offline_max_tokens,
                    100,
                    "offline",
                    sem_off,
                    offline,
                )
            )
            for p in offline_prompts
        ]
        await asyncio.sleep(args.online_delay_s)
        on_tasks = [
            asyncio.create_task(
                one(
                    session,
                    url,
                    args.model,
                    p,
                    args.online_max_tokens,
                    0,
                    "online",
                    sem_on,
                    online,
                )
            )
            for p in online_prompts
        ]
        t0 = time.perf_counter()
        await asyncio.gather(*off_tasks, *on_tasks)
        dur = time.perf_counter() - t0

    result = {
        "label": args.label,
        "duration_s": dur,
        "online": {
            "ok": online.ok,
            "fail": online.fail,
            "status_counts": {
                str(s): online.status.count(s) for s in sorted(set(online.status))
            },
            "latency_mean_ms": (sum(online.latencies) / max(1, len(online.latencies)))
            * 1000.0,
            "latency_p90_ms": _pct(online.latencies, 90),
        },
        "offline": {
            "ok": offline.ok,
            "fail": offline.fail,
            "status_counts": {
                str(s): offline.status.count(s) for s in sorted(set(offline.status))
            },
            "latency_mean_ms": (sum(offline.latencies) / max(1, len(offline.latencies)))
            * 1000.0,
            "latency_p90_ms": _pct(offline.latencies, 90),
        },
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8020")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="slack_priority")
    p.add_argument("--num-offline", type=int, default=4)
    p.add_argument("--num-online", type=int, default=32)
    p.add_argument("--offline-chars", type=int, default=24000)
    p.add_argument("--offline-max-tokens", type=int, default=64)
    p.add_argument("--online-max-tokens", type=int, default=32)
    p.add_argument("--offline-concurrency", type=int, default=4)
    p.add_argument("--online-concurrency", type=int, default=16)
    p.add_argument("--online-delay-s", type=float, default=0.3)
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
