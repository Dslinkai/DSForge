#!/usr/bin/env python3
"""Skewed hot/cold serving bench for ThermaKV Heat vs LRU.

75% requests reuse 2 hot long prefixes; 25% are unique cold prompts.
Forces CPU-tier eviction under cache pressure so policy differences show up.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass

import aiohttp


def _pad_tokens_approx(text: str, target_chars: int) -> str:
    # Roughly ~4 chars/token for English-like filler.
    if len(text) >= target_chars:
        return text[:target_chars]
    filler = (" alpha beta gamma delta epsilon zeta eta theta " * 200).strip()
    out = text
    while len(out) < target_chars:
        out += "\n" + filler
    return out[:target_chars]


@dataclass
class Stats:
    ok: int = 0
    fail: int = 0
    ttfts: list[float] | None = None
    latencies: list[float] | None = None
    out_tokens: int = 0
    in_chars: int = 0

    def __post_init__(self) -> None:
        self.ttfts = []
        self.latencies = []


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    sem: asyncio.Semaphore,
    stats: Stats,
) -> None:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    async with sem:
        t0 = time.perf_counter()
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=600)) as resp:
                body = await resp.json()
                t1 = time.perf_counter()
                if resp.status != 200:
                    stats.fail += 1
                    return
                choice = body["choices"][0]
                text = choice.get("text") or ""
                usage = body.get("usage") or {}
                stats.ok += 1
                stats.latencies.append(t1 - t0)
                # Non-stream: approximate TTFT as full latency / 2 is bad;
                # use full latency as proxy when stream disabled, and also
                # record completion tokens.
                stats.ttfts.append(t1 - t0)
                stats.out_tokens += int(usage.get("completion_tokens") or max(1, len(text.split())))
                stats.in_chars += len(prompt)
        except Exception:
            stats.fail += 1


async def run(args: argparse.Namespace) -> dict:
    rng = random.Random(args.seed)
    hot_a = _pad_tokens_approx("HOTDOC_A system manual shared context.", args.hot_chars)
    hot_b = _pad_tokens_approx("HOTDOC_B policy handbook shared context.", args.hot_chars)

    prompts: list[str] = []
    for i in range(args.num_prompts):
        if rng.random() < args.hot_ratio:
            base = hot_a if rng.random() < 0.5 else hot_b
            prompts.append(base + f"\nQuestion-{i}: summarize section {i % 17}.")
        else:
            cold = _pad_tokens_approx(f"COLDDOC_{i}_{rng.randrange(1 << 30)} unique material.", args.cold_chars)
            prompts.append(cold + f"\nAsk-{i}: give one keyword.")

    stats = Stats()
    sem = asyncio.Semaphore(args.max_concurrency)
    url = args.base_url.rstrip("/") + "/v1/completions"
    t_start = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        # warm hot prefixes once
        for warm in (hot_a + "\nWarmA", hot_b + "\nWarmB"):
            await one_request(session, url, args.model, warm, 8, sem, Stats())
        await asyncio.gather(
            *[
                one_request(session, url, args.model, p, args.max_tokens, sem, stats)
                for p in prompts
            ]
        )
    dur = time.perf_counter() - t_start
    ttfts = sorted(stats.ttfts or [])
    def pct(p: float) -> float:
        if not ttfts:
            return 0.0
        idx = min(len(ttfts) - 1, max(0, int(round((p / 100.0) * (len(ttfts) - 1)))))
        return ttfts[idx] * 1000.0

    result = {
        "label": args.label,
        "duration_s": dur,
        "ok": stats.ok,
        "fail": stats.fail,
        "output_tok_s": stats.out_tokens / dur if dur > 0 else 0.0,
        "req_s": stats.ok / dur if dur > 0 else 0.0,
        "latency_mean_ms": (sum(stats.latencies or []) / max(1, len(stats.latencies or []))) * 1000.0,
        "latency_p50_ms": pct(50),
        "latency_p90_ms": pct(90),
        "latency_p99_ms": pct(99),
        "latencies_ms": [x * 1000.0 for x in (stats.latencies or [])],
        "hot_ratio": args.hot_ratio,
        "num_prompts": args.num_prompts,
        "max_concurrency": args.max_concurrency,
        "hot_chars": args.hot_chars,
        "cold_chars": args.cold_chars,
        "max_tokens": args.max_tokens,
    }
    summary = {k: v for k, v in result.items() if k != "latencies_ms"}
    summary["n_latencies"] = len(result["latencies_ms"])
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8014")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="hot_cold")
    p.add_argument("--num-prompts", type=int, default=80)
    p.add_argument("--max-concurrency", type=int, default=12)
    p.add_argument("--hot-ratio", type=float, default=0.75)
    p.add_argument("--hot-chars", type=int, default=16000)  # ~4k tokens
    p.add_argument("--cold-chars", type=int, default=16000)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
