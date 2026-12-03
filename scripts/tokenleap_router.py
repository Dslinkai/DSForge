#!/usr/bin/env python3
"""Thin TokenLeap HTTP router: classify or round-robin → backends.

Protocols:
  - wc/experiments/2026-11-27-tf06-tokenleap-router.md (classify)
  - wc/experiments/2026-11-30-tf06-router-parallel-yield.md (classify | round_robin)
"""

from __future__ import annotations

import argparse
import itertools
import json
import threading
import time
from collections import Counter
from typing import Any

import aiohttp
from aiohttp import web


def classify(prompt: str) -> str:
    if "Copy the following text exactly" in prompt:
        return "ngram"
    if "LONGDOC_" in prompt or "ShortQ-" in prompt or len(prompt) >= 8000:
        return "b3"
    return "eagle"


class RouterState:
    def __init__(self, backends: dict[str, str], model: str, mode: str) -> None:
        self.backends = backends
        self.backend_order = list(backends.keys())
        self.model = model
        self.mode = mode
        self.counts: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self.started = time.time()
        self._session: aiohttp.ClientSession | None = None
        self._rr = itertools.cycle(self.backend_order)
        self._lock = threading.Lock()

    def pick_route(self, prompt: str) -> str:
        if self.mode == "round_robin":
            with self._lock:
                return next(self._rr)
        return classify(prompt)

    def reset_counts(self) -> None:
        with self._lock:
            self.counts.clear()
            self.errors.clear()

    async def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=900)
            )
        return self._session


async def handle_completions(request: web.Request) -> web.Response:
    state: RouterState = request.app["state"]
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json"}, status=400)

    prompt = body.get("prompt") or ""
    if isinstance(prompt, list):
        prompt = "".join(str(x) for x in prompt)
    route = state.pick_route(str(prompt))
    state.counts[route] += 1
    upstream = state.backends[route].rstrip("/") + "/v1/completions"
    if not body.get("model"):
        body = {**body, "model": state.model}

    sess = await state.session()
    try:
        async with sess.post(upstream, json=body) as resp:
            raw = await resp.read()
            return web.Response(
                body=raw,
                status=resp.status,
                content_type=resp.content_type or "application/json",
                headers={
                    "X-DSForge-Route": route,
                    "X-DSForge-Mode": state.mode,
                    "X-DSForge-Upstream": upstream,
                },
            )
    except Exception as exc:
        state.errors[route] += 1
        return web.json_response(
            {"error": f"upstream {route}: {exc}"}, status=502
        )


async def handle_models(request: web.Request) -> web.Response:
    state: RouterState = request.app["state"]
    sess = await state.session()
    for name in state.backend_order:
        url = state.backends[name].rstrip("/") + "/v1/models"
        try:
            async with sess.get(url) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return web.json_response(data)
        except Exception:
            continue
    return web.json_response({"error": "no backend ready"}, status=503)


async def handle_stats(request: web.Request) -> web.Response:
    state: RouterState = request.app["state"]
    return web.json_response(
        {
            "mode": state.mode,
            "uptime_s": time.time() - state.started,
            "route_counts": dict(state.counts),
            "route_errors": dict(state.errors),
            "backends": state.backends,
            "rules": {
                "mode": state.mode,
                "ngram": "Copy the following text exactly",
                "b3": "LONGDOC_ | ShortQ- | len>=8000",
                "eagle": "default (chat)",
                "round_robin": "cycle backends equally",
            },
        }
    )


async def handle_reset_stats(request: web.Request) -> web.Response:
    state: RouterState = request.app["state"]
    state.reset_counts()
    return web.json_response({"ok": True, "route_counts": dict(state.counts)})


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--mode",
        choices=("classify", "round_robin"),
        default="classify",
    )
    p.add_argument("--b3-url", default="http://127.0.0.1:8014")
    p.add_argument("--eagle-url", default="http://127.0.0.1:8015")
    p.add_argument("--ngram-url", default="http://127.0.0.1:8016")
    args = p.parse_args()

    state = RouterState(
        {
            "b3": args.b3_url,
            "eagle": args.eagle_url,
            "ngram": args.ngram_url,
        },
        model=args.model,
        mode=args.mode,
    )
    app = web.Application()
    app["state"] = state
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/stats", handle_stats)
    app.router.add_post("/reset_stats", handle_reset_stats)
    app.router.add_post("/v1/completions", handle_completions)

    print(
        json.dumps(
            {
                "router": f"http://{args.host}:{args.port}",
                "mode": args.mode,
                "backends": state.backends,
            }
        ),
        flush=True,
    )
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
