#!/usr/bin/env python3
"""Agent-style: long shared doc ingest + short follow-ups with streaming TTFT.

Protocol: wc/experiments/2026-11-27-agent-long-prefill-yield.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass, field

import aiohttp


def _pad(text: str, n: int) -> str:
    if len(text) >= n:
        return text[:n]
    filler = (" alpha beta gamma delta epsilon zeta eta theta " * 400).strip()
    out = text
    while len(out) < n:
        out += "\n" + filler
    return out[:n]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx] * 1000.0


@dataclass
class Wave:
    ok: int = 0
    fail: int = 0
    ttfts: list[float] = field(default_factory=list)
    e2e: list[float] = field(default_factory=list)
    out_tokens: int = 0
    duration_s: float = 0.0


async def one_stream(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    wave: Wave,
) -> None:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft: float | None = None
    usage_tokens = 0
    text_bits: list[str] = []
    try:
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=900)
        ) as resp:
            if resp.status != 200:
                wave.fail += 1
                return
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if ttft is None:
                    choices = obj.get("choices") or []
                    piece = ""
                    if choices:
                        piece = (choices[0].get("text") or "") or (
                            (choices[0].get("delta") or {}).get("content") or ""
                        )
                    # first SSE payload counts as first token time even if empty delta
                    ttft = time.perf_counter() - t0
                    if piece:
                        text_bits.append(piece)
                else:
                    choices = obj.get("choices") or []
                    if choices:
                        piece = (choices[0].get("text") or "") or (
                            (choices[0].get("delta") or {}).get("content") or ""
                        )
                        if piece:
                            text_bits.append(piece)
                if obj.get("usage"):
                    usage_tokens = int(obj["usage"].get("completion_tokens") or 0)
            t1 = time.perf_counter()
            wave.ok += 1
            wave.ttfts.append(ttft if ttft is not None else t1 - t0)
            wave.e2e.append(t1 - t0)
            if usage_tokens <= 0:
                usage_tokens = max(1, len("".join(text_bits).split()))
            wave.out_tokens += usage_tokens
    except Exception:
        wave.fail += 1


async def run(args: argparse.Namespace) -> dict:
    ingest_base = (args.ingest_base_url or args.base_url).rstrip("/")
    ask_base = (args.ask_base_url or args.base_url).rstrip("/")
    ingest_url = ingest_base + "/v1/completions"
    ask_url = ask_base + "/v1/completions"
    shared = _pad("AGENT_DOC seed=%d shared knowledge base." % args.seed, args.prefix_chars)
    ingest_prompt = shared + "\nConfirm you loaded the document with one short sentence."
    ask_prompts = [
        f"{shared}\nQ{i}: In one sentence, what theme appears near offset {i * 97}?"
        for i in range(args.num_ask)
    ]

    ingest = Wave()
    ask = Wave()
    async with aiohttp.ClientSession() as session:
        if not args.skip_ingest:
            t_ing = time.perf_counter()
            await one_stream(
                session,
                ingest_url,
                args.model,
                ingest_prompt,
                args.ingest_max_tokens,
                ingest,
            )
            ingest.duration_s = time.perf_counter() - t_ing
            if args.num_ask > 0:
                await asyncio.sleep(0.3)

        if args.num_ask > 0:
            sem = asyncio.Semaphore(args.ask_concurrency)

            async def ask_one(p: str) -> None:
                async with sem:
                    await one_stream(
                        session, ask_url, args.model, p, args.ask_max_tokens, ask
                    )

            t_ask = time.perf_counter()
            await asyncio.gather(*[ask_one(p) for p in ask_prompts])
            ask.duration_s = time.perf_counter() - t_ask

    total_tok = ingest.out_tokens + ask.out_tokens
    total_dur = ingest.duration_s + ask.duration_s
    result = {
        "label": args.label,
        "prefix_chars": args.prefix_chars,
        "num_ask": args.num_ask,
        "ask_concurrency": args.ask_concurrency,
        "skip_ingest": bool(args.skip_ingest),
        "ingest_base_url": ingest_base,
        "ask_base_url": ask_base,
        "ingest_ok": ingest.ok,
        "ingest_fail": ingest.fail,
        "ingest_duration_s": ingest.duration_s,
        "ingest_out_tokens": ingest.out_tokens,
        "ingest_ttft_ms": _pct(ingest.ttfts, 50),
        "ask_ok": ask.ok,
        "ask_fail": ask.fail,
        "ask_duration_s": ask.duration_s,
        "ask_out_tokens": ask.out_tokens,
        "ask_ttft_p50_ms": _pct(ask.ttfts, 50),
        "ask_ttft_p90_ms": _pct(ask.ttfts, 90),
        "ask_e2e_p50_ms": _pct(ask.e2e, 50),
        "ask_e2e_p90_ms": _pct(ask.e2e, 90),
        "out_tokens": total_tok,
        "duration_s": total_dur,
        "yield_tok_per_gpu_s": total_tok / total_dur if total_dur else 0.0,
        "fail": ingest.fail + ask.fail,
        "seed": args.seed,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8014")
    p.add_argument(
        "--ingest-base-url",
        default="",
        help="Override ingest host (default: --base-url). TF-01b: instance A.",
    )
    p.add_argument(
        "--ask-base-url",
        default="",
        help="Override ask host (default: --base-url). TF-01b: instance B.",
    )
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="agent_prefix")
    p.add_argument("--prefix-chars", type=int, default=48000)
    p.add_argument("--num-ask", type=int, default=24)
    p.add_argument("--ask-concurrency", type=int, default=8)
    p.add_argument("--ingest-max-tokens", type=int, default=16)
    p.add_argument("--ask-max-tokens", type=int, default=64)
    p.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Ask-only (prefix already filled elsewhere, e.g. instance A).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
