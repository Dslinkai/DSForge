#!/usr/bin/env python3
"""Low-concurrency decode bench for speculative decoding.

mode=chat: ordinary short questions (realistic).
mode=copy: prompts that ask the model to echo a repeated sentence (ngram-friendly).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass, field

import aiohttp


@dataclass
class Stats:
    ok: int = 0
    fail: int = 0
    latencies: list[float] = field(default_factory=list)
    out_tokens: int = 0


def _prompts(mode: str, n: int) -> list[str]:
    if mode == "copy":
        sentence = "The quick brown fox jumps over the lazy dog."
        block = " ".join([sentence] * 8)
        return [
            f"Copy the following text exactly, then stop.\n{block}\nCopy:"
            for _ in range(n)
        ]
    return [
        f"Q{i}: In one paragraph, explain why cache locality matters for request {i}."
        for i in range(n)
    ]


async def one(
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
                if resp.status != 200:
                    stats.fail += 1
                    return
                usage = body.get("usage") or {}
                text = (body.get("choices") or [{}])[0].get("text") or ""
                stats.ok += 1
                stats.latencies.append(time.perf_counter() - t0)
                stats.out_tokens += int(usage.get("completion_tokens") or max(1, len(text.split())))
        except Exception:
            stats.fail += 1


async def run(args: argparse.Namespace) -> dict:
    prompts = _prompts(args.mode, args.num_prompts)
    stats = Stats()
    sem = asyncio.Semaphore(args.max_concurrency)
    url = args.base_url.rstrip("/") + "/v1/completions"
    t0 = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        await asyncio.gather(
            *[one(session, url, args.model, p, args.max_tokens, sem, stats) for p in prompts]
        )
    dur = time.perf_counter() - t0
    lats = stats.latencies
    result = {
        "label": args.label,
        "mode": args.mode,
        "duration_s": dur,
        "ok": stats.ok,
        "fail": stats.fail,
        "output_tok_s": stats.out_tokens / dur if dur else 0.0,
        "latency_mean_ms": (sum(lats) / max(1, len(lats))) * 1000.0,
        "num_prompts": args.num_prompts,
        "max_concurrency": args.max_concurrency,
        "max_tokens": args.max_tokens,
        "out_tokens": stats.out_tokens,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8014")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="decode")
    p.add_argument("--mode", choices=("chat", "copy"), default="chat")
    p.add_argument("--num-prompts", type=int, default=16)
    p.add_argument("--max-concurrency", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
