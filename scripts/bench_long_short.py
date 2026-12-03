#!/usr/bin/env python3
"""Long+short mixed serving bench for scheduler long-prefill threshold.

Starts a few long prefills, then floods concurrent short requests while
longs are still running. Reports short vs long latency separately so
starvation / interleaving effects show up.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import aiohttp


def _pad(text: str, target_chars: int) -> str:
    if len(text) >= target_chars:
        return text[:target_chars]
    filler = (" alpha beta gamma delta epsilon zeta eta theta " * 200).strip()
    out = text
    while len(out) < target_chars:
        out += "\n" + filler
    return out[:target_chars]


@dataclass
class ReqStats:
    ok: int = 0
    fail: int = 0
    latencies: list[float] = field(default_factory=list)
    out_tokens: int = 0


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx] * 1000.0


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    stats: ReqStats,
) -> None:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=900)) as resp:
            body = await resp.json()
            t1 = time.perf_counter()
            if resp.status != 200:
                stats.fail += 1
                return
            usage = body.get("usage") or {}
            text = (body.get("choices") or [{}])[0].get("text") or ""
            stats.ok += 1
            stats.latencies.append(t1 - t0)
            stats.out_tokens += int(usage.get("completion_tokens") or max(1, len(text.split())))
    except Exception:
        stats.fail += 1


async def run(args: argparse.Namespace) -> dict:
    rng = random.Random(args.seed)
    url = args.base_url.rstrip("/") + "/v1/completions"
    long_stats = ReqStats()
    short_stats = ReqStats()

    long_prompts = [
        _pad(f"LONGDOC_{i} detailed report body.", args.long_chars)
        + f"\nTask-{i}: write a one-line abstract."
        for i in range(args.num_long)
    ]
    short_prompts = [
        f"ShortQ-{i}-{rng.randrange(1 << 20)}: reply with one word."
        for i in range(args.num_short)
    ]

    t_start = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        # Kick off long prefills first (no semaphore — they occupy the engine).
        long_tasks = [
            asyncio.create_task(
                one_request(session, url, args.model, p, args.long_max_tokens, long_stats)
            )
            for p in long_prompts
        ]
        # Brief pause so longs enter RUNNING before short flood.
        await asyncio.sleep(args.short_delay_s)

        sem = asyncio.Semaphore(args.short_concurrency)

        async def short_one(p: str) -> None:
            async with sem:
                await one_request(session, url, args.model, p, args.short_max_tokens, short_stats)

        await asyncio.gather(*[short_one(p) for p in short_prompts])
        await asyncio.gather(*long_tasks)

    dur = time.perf_counter() - t_start
    result = {
        "label": args.label,
        "duration_s": dur,
        "long_ok": long_stats.ok,
        "long_fail": long_stats.fail,
        "short_ok": short_stats.ok,
        "short_fail": short_stats.fail,
        "long_latency_mean_ms": (
            sum(long_stats.latencies) / max(1, len(long_stats.latencies))
        )
        * 1000.0,
        "long_latency_p50_ms": _pct(long_stats.latencies, 50),
        "long_latency_p90_ms": _pct(long_stats.latencies, 90),
        "short_latency_mean_ms": (
            sum(short_stats.latencies) / max(1, len(short_stats.latencies))
        )
        * 1000.0,
        "short_latency_p50_ms": _pct(short_stats.latencies, 50),
        "short_latency_p90_ms": _pct(short_stats.latencies, 90),
        "short_latency_p99_ms": _pct(short_stats.latencies, 99),
        "short_latencies_ms": [x * 1000.0 for x in short_stats.latencies],
        "long_latencies_ms": [x * 1000.0 for x in long_stats.latencies],
        "output_tok_s": (long_stats.out_tokens + short_stats.out_tokens) / dur if dur else 0.0,
        "num_long": args.num_long,
        "num_short": args.num_short,
        "long_chars": args.long_chars,
        "short_concurrency": args.short_concurrency,
        "short_delay_s": args.short_delay_s,
    }
    summary = {
        k: v
        for k, v in result.items()
        if k not in ("short_latencies_ms", "long_latencies_ms")
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8014")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="long_short")
    p.add_argument("--num-long", type=int, default=2)
    p.add_argument("--num-short", type=int, default=60)
    p.add_argument("--long-chars", type=int, default=48000)  # ~12k tokens
    p.add_argument("--long-max-tokens", type=int, default=16)
    p.add_argument("--short-max-tokens", type=int, default=16)
    p.add_argument("--short-concurrency", type=int, default=16)
    p.add_argument("--short-delay-s", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
