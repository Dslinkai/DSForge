#!/usr/bin/env python3
"""TF-11 composite yield: long_short + chat + copy waves → tok / GPU-s.

Protocol: wc/experiments/2026-11-27-composite-token-yield.md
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


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx] * 1000.0


@dataclass
class Stats:
    ok: int = 0
    fail: int = 0
    latencies: list[float] = field(default_factory=list)
    out_tokens: int = 0


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    stats: Stats,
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
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=900)
        ) as resp:
            body = await resp.json()
            t1 = time.perf_counter()
            if resp.status != 200:
                stats.fail += 1
                return
            usage = body.get("usage") or {}
            text = (body.get("choices") or [{}])[0].get("text") or ""
            stats.ok += 1
            stats.latencies.append(t1 - t0)
            stats.out_tokens += int(
                usage.get("completion_tokens") or max(1, len(text.split()))
            )
    except Exception:
        stats.fail += 1


async def wave_long_short(session: aiohttp.ClientSession, args: argparse.Namespace) -> dict:
    url = args.base_url.rstrip("/") + "/v1/completions"
    rng = random.Random(args.seed)
    long_stats, short_stats = Stats(), Stats()
    long_prompts = [
        _pad(f"LONGDOC_{i} detailed report body.", args.long_chars)
        + f"\nTask-{i}: write a one-line abstract."
        for i in range(args.num_long)
    ]
    short_prompts = [
        f"ShortQ-{i}-{rng.randrange(1 << 20)}: reply with one word."
        for i in range(args.num_short)
    ]
    t0 = time.perf_counter()
    long_tasks = [
        asyncio.create_task(
            one_request(session, url, args.model, p, args.long_max_tokens, long_stats)
        )
        for p in long_prompts
    ]
    await asyncio.sleep(args.short_delay_s)
    sem = asyncio.Semaphore(args.short_concurrency)

    async def short_one(p: str) -> None:
        async with sem:
            await one_request(session, url, args.model, p, args.short_max_tokens, short_stats)

    await asyncio.gather(*[short_one(p) for p in short_prompts])
    await asyncio.gather(*long_tasks)
    dur = time.perf_counter() - t0
    out_tokens = long_stats.out_tokens + short_stats.out_tokens
    return {
        "wave": "long_short",
        "duration_s": dur,
        "out_tokens": out_tokens,
        "ok": long_stats.ok + short_stats.ok,
        "fail": long_stats.fail + short_stats.fail,
        "output_tok_s": out_tokens / dur if dur else 0.0,
        "short_p90_ms": _pct(short_stats.latencies, 90),
        "long_ok": long_stats.ok,
        "short_ok": short_stats.ok,
    }


async def wave_decode(
    session: aiohttp.ClientSession, args: argparse.Namespace, mode: str
) -> dict:
    url = args.base_url.rstrip("/") + "/v1/completions"
    if mode == "copy":
        sentence = "The quick brown fox jumps over the lazy dog."
        block = " ".join([sentence] * 8)
        prompts = [
            f"Copy the following text exactly, then stop.\n{block}\nCopy:"
            for _ in range(args.num_decode)
        ]
    else:
        prompts = [
            f"Q{i}: In one paragraph, explain why cache locality matters for request {i}."
            for i in range(args.num_decode)
        ]
    stats = Stats()
    sem = asyncio.Semaphore(args.decode_concurrency)
    t0 = time.perf_counter()

    async def one(p: str) -> None:
        async with sem:
            await one_request(session, url, args.model, p, args.decode_max_tokens, stats)

    await asyncio.gather(*[one(p) for p in prompts])
    dur = time.perf_counter() - t0
    return {
        "wave": mode,
        "duration_s": dur,
        "out_tokens": stats.out_tokens,
        "ok": stats.ok,
        "fail": stats.fail,
        "output_tok_s": stats.out_tokens / dur if dur else 0.0,
        "latency_mean_ms": (sum(stats.latencies) / max(1, len(stats.latencies))) * 1000.0,
    }


async def wave_mixed(session: aiohttp.ClientSession, args: argparse.Namespace) -> dict:
    """Fire long/short/chat/copy concurrently — one wall clock (TF-06 parallel)."""
    url = args.base_url.rstrip("/") + "/v1/completions"
    rng = random.Random(args.seed)
    long_stats, short_stats, chat_stats, copy_stats = Stats(), Stats(), Stats(), Stats()

    long_prompts = [
        _pad(f"LONGDOC_{i} detailed report body.", args.long_chars)
        + f"\nTask-{i}: write a one-line abstract."
        for i in range(args.num_long)
    ]
    short_prompts = [
        f"ShortQ-{i}-{rng.randrange(1 << 20)}: reply with one word."
        for i in range(args.num_short)
    ]
    n_chat = args.num_chat if args.num_chat is not None else args.num_decode
    n_copy = args.num_copy if args.num_copy is not None else args.num_decode
    chat_prompts = [
        f"Q{i}: In one paragraph, explain why cache locality matters for request {i}."
        for i in range(n_chat)
    ]
    sentence = "The quick brown fox jumps over the lazy dog."
    block = " ".join([sentence] * 8)
    copy_prompts = [
        f"Copy the following text exactly, then stop.\n{block}\nCopy:"
        for _ in range(n_copy)
    ]

    short_sem = asyncio.Semaphore(args.short_concurrency)
    decode_sem = asyncio.Semaphore(args.decode_concurrency)

    async def limited(sem: asyncio.Semaphore, prompt: str, max_tok: int, stats: Stats) -> None:
        async with sem:
            await one_request(session, url, args.model, prompt, max_tok, stats)

    t0 = time.perf_counter()
    tasks = [
        asyncio.create_task(
            one_request(session, url, args.model, p, args.long_max_tokens, long_stats)
        )
        for p in long_prompts
    ]
    tasks += [
        asyncio.create_task(
            limited(short_sem, p, args.short_max_tokens, short_stats)
        )
        for p in short_prompts
    ]
    tasks += [
        asyncio.create_task(limited(decode_sem, p, args.decode_max_tokens, chat_stats))
        for p in chat_prompts
    ]
    tasks += [
        asyncio.create_task(limited(decode_sem, p, args.decode_max_tokens, copy_stats))
        for p in copy_prompts
    ]
    await asyncio.gather(*tasks)
    dur = time.perf_counter() - t0
    out_tokens = (
        long_stats.out_tokens
        + short_stats.out_tokens
        + chat_stats.out_tokens
        + copy_stats.out_tokens
    )
    ok = long_stats.ok + short_stats.ok + chat_stats.ok + copy_stats.ok
    fail = long_stats.fail + short_stats.fail + chat_stats.fail + copy_stats.fail
    return {
        "wave": "mixed",
        "duration_s": dur,
        "out_tokens": out_tokens,
        "ok": ok,
        "fail": fail,
        "output_tok_s": out_tokens / dur if dur else 0.0,
        "long_ok": long_stats.ok,
        "short_ok": short_stats.ok,
        "chat_ok": chat_stats.ok,
        "copy_ok": copy_stats.ok,
        "n_long": len(long_prompts),
        "n_short": len(short_prompts),
        "n_chat": n_chat,
        "n_copy": n_copy,
        "short_p90_ms": _pct(short_stats.latencies, 90),
    }


async def run(args: argparse.Namespace) -> dict:
    waves: list[dict] = []
    async with aiohttp.ClientSession() as session:
        if args.wave == "mixed":
            waves.append(await wave_mixed(session, args))
        else:
            if args.wave in ("long_short", "all"):
                waves.append(await wave_long_short(session, args))
            if args.wave in ("chat", "all"):
                waves.append(await wave_decode(session, args, "chat"))
            if args.wave in ("copy", "all"):
                waves.append(await wave_decode(session, args, "copy"))

    total_tokens = sum(w["out_tokens"] for w in waves)
    total_dur = sum(w["duration_s"] for w in waves)
    total_fail = sum(w["fail"] for w in waves)
    total_ok = sum(w["ok"] for w in waves)
    fleet = total_tokens / total_dur if total_dur else 0.0
    n_gpu = max(1, int(args.n_gpu))
    result = {
        "label": args.label,
        "wave_mode": args.wave,
        "waves": waves,
        "out_tokens": total_tokens,
        "duration_s": total_dur,
        "ok": total_ok,
        "fail": total_fail,
        "fleet_tok_s": fleet,
        "n_gpu": n_gpu,
        "yield_tok_per_gpu_s": fleet / n_gpu,
        "seed": args.seed,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "waves"}, indent=2))
    print(json.dumps({"waves": waves}, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8014")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="composite")
    p.add_argument(
        "--wave",
        choices=("long_short", "chat", "copy", "all", "mixed"),
        default="all",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-long", type=int, default=2)
    p.add_argument("--num-short", type=int, default=40)
    p.add_argument("--long-chars", type=int, default=48000)
    p.add_argument("--long-max-tokens", type=int, default=64)
    p.add_argument("--short-max-tokens", type=int, default=32)
    p.add_argument("--short-concurrency", type=int, default=12)
    p.add_argument("--short-delay-s", type=float, default=0.5)
    p.add_argument("--num-decode", type=int, default=16)
    p.add_argument(
        "--num-chat",
        type=int,
        default=None,
        help="Chat prompts in mixed wave (default: --num-decode)",
    )
    p.add_argument(
        "--num-copy",
        type=int,
        default=None,
        help="Copy prompts in mixed wave (default: --num-decode)",
    )
    p.add_argument("--decode-concurrency", type=int, default=8)
    p.add_argument("--decode-max-tokens", type=int, default=128)
    p.add_argument("--n-gpu", type=int, default=1, help="Divide fleet tok/s by this for per-GPU yield")
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
