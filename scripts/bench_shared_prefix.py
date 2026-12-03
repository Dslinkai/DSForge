#!/usr/bin/env python3
"""Shared-prefix warm then measure: wave2 should benefit from APC."""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import aiohttp


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx] * 1000.0


async def one(
    session: aiohttp.ClientSession, url: str, model: str, prompt: str, max_tokens: int
) -> float | None:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=600)) as resp:
            await resp.json()
            t1 = time.perf_counter()
            if resp.status != 200:
                return None
            return t1 - t0
    except Exception:
        return None


async def run(args: argparse.Namespace) -> dict:
    url = args.base_url.rstrip("/") + "/v1/completions"
    filler = (" alpha beta gamma delta epsilon zeta eta theta " * 400).strip()
    shared = ("SHARED_PREFIX_DOC " + filler)[: args.prefix_chars]
    d_chars = args.distractor_chars if args.distractor_chars > 0 else args.prefix_chars

    def prompt(i: int, tag: str) -> str:
        return f"{shared}\nQuestion-{tag}-{i}: reply with one word."

    def distractor(i: int) -> str:
        # Unique long prefix per i — fills local KV; must not match SHARED.
        body = (f"DISTRACTOR_{i}_" + filler)[:d_chars]
        return f"{body}\nDistract-{i}: reply with one word."

    distractors = [distractor(i) for i in range(max(0, args.distractors))]
    warm = [prompt(i, "warm") for i in range(args.num_prompts)]
    meas = [] if args.skip_meas else [prompt(i, "meas") for i in range(args.num_prompts)]

    async with aiohttp.ClientSession() as session:
        sem = asyncio.Semaphore(args.concurrency)

        async def go(p: str, bucket: list[float]) -> None:
            async with sem:
                lat = await one(session, url, args.model, p, args.max_tokens)
                if lat is not None:
                    bucket.append(lat)

        wave_order = args.wave_order
        distractor_lats: list[float] = []
        distractor_dur = 0.0
        warm_lats: list[float] = []
        warm_dur = 0.0
        meas_lats: list[float] = []
        meas_dur = 0.0

        async def run_distract() -> None:
            nonlocal distractor_dur
            if not distractors:
                return
            t_d = time.perf_counter()
            await asyncio.gather(*[go(p, distractor_lats) for p in distractors])
            distractor_dur = time.perf_counter() - t_d
            await asyncio.sleep(0.5)

        async def run_warm() -> None:
            nonlocal warm_dur
            t0 = time.perf_counter()
            await asyncio.gather(*[go(p, warm_lats) for p in warm])
            warm_dur = time.perf_counter() - t0

        async def run_meas() -> None:
            nonlocal meas_dur
            if args.skip_meas:
                return
            await asyncio.sleep(0.5)
            t1 = time.perf_counter()
            await asyncio.gather(*[go(p, meas_lats) for p in meas])
            meas_dur = time.perf_counter() - t1

        # distract-warm-meas: G1 first-touch under pressure.
        # warm-distract-meas: F2 — APC warm, then GPU pressure, then meas (MP restore?).
        # distract-meas: H4 — after external warm(+pin); only pressure then meas.
        if wave_order == "warm-distract-meas":
            await run_warm()
            await run_distract()
            await run_meas()
        elif wave_order == "distract-meas":
            await run_distract()
            await run_meas()
        else:
            await run_distract()
            await run_warm()
            await run_meas()

    result = {
        "label": args.label,
        "prefix_chars": args.prefix_chars,
        "num_prompts": args.num_prompts,
        "concurrency": args.concurrency,
        "wave_order": args.wave_order,
        "distractors": len(distractors),
        "distractor_chars": d_chars,
        "skip_meas": bool(args.skip_meas),
        "distractor_ok": len(distractor_lats),
        "warm_ok": len(warm_lats),
        "meas_ok": len(meas_lats),
        "distractor_mean_ms": (sum(distractor_lats) / max(1, len(distractor_lats))) * 1000.0
        if distractor_lats
        else 0.0,
        "distractor_p90_ms": _pct(distractor_lats, 90),
        "distractor_duration_s": distractor_dur,
        "warm_mean_ms": (sum(warm_lats) / max(1, len(warm_lats))) * 1000.0,
        "warm_p90_ms": _pct(warm_lats, 90),
        "first_p90_ms": _pct(warm_lats, 90),  # probe P90 (F1b / G1 primary)
        "probe_p90_ms": _pct(warm_lats, 90),
        "meas_mean_ms": (sum(meas_lats) / max(1, len(meas_lats))) * 1000.0,
        "meas_p50_ms": _pct(meas_lats, 50),
        "meas_p90_ms": _pct(meas_lats, 90),
        "warm_duration_s": warm_dur,
        "meas_duration_s": meas_dur,
        "meas_latencies_ms": [x * 1000.0 for x in meas_lats],
        "first_latencies_ms": [x * 1000.0 for x in warm_lats],
        "distractor_latencies_ms": [x * 1000.0 for x in distractor_lats],
    }
    summary = {
        k: v
        for k, v in result.items()
        if k
        not in ("meas_latencies_ms", "first_latencies_ms", "distractor_latencies_ms")
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8016")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="shared_prefix")
    p.add_argument("--prefix-chars", type=int, default=16000)  # ~4k tokens-ish
    p.add_argument("--num-prompts", type=int, default=24)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument(
        "--distractors",
        type=int,
        default=0,
        help="Unique long prompts before SHARED probe (capacity pressure).",
    )
    p.add_argument(
        "--distractor-chars",
        type=int,
        default=0,
        help="Distractor prefix length; 0 = same as --prefix-chars.",
    )
    p.add_argument(
        "--skip-meas",
        action="store_true",
        help="Only run the first/warm wave (cross-instance first-touch).",
    )
    p.add_argument(
        "--wave-order",
        choices=("distract-warm-meas", "warm-distract-meas", "distract-meas"),
        default="distract-warm-meas",
        help="Wave sequence. distract-meas = H4 after external warm(+pin).",
    )
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
