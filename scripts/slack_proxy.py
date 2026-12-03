#!/usr/bin/env python3
"""Thin SlackBatch admit proxy in front of vLLM.

- Classifies requests via header X-DSForge-Class: online|offline (default online)
- Injects/overrides JSON body `priority` (online=0, offline=100) unless already set
- When Slack enabled and tier>=1: reject offline with 503
- Side HTTP control plane on --control-port: GET /slack, POST /yield {"tier":N}

Default OFF unless DSFORGE_SLACK_ENABLE=1.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins"))

import slack_batch as sb  # noqa: E402


def _classify(request: web.Request, body: dict) -> str:
    h = (request.headers.get("X-DSForge-Class") or "").strip().lower()
    if h in ("online", "offline"):
        return h
    c = str(body.get("dsforge_class") or "").strip().lower()
    if c in ("online", "offline"):
        return c
    # Heuristic: high priority number ⇒ offline batch
    try:
        pri = int(body.get("priority", 0))
    except (TypeError, ValueError):
        pri = 0
    return "offline" if pri >= 50 else "online"


def _ensure_priority(body: dict, cls: str) -> dict:
    out = dict(body)
    if "priority" not in out:
        out["priority"] = 0 if cls == "online" else 100
    return out


async def handle_forward(request: web.Request) -> web.Response:
    backend = request.app["backend"].rstrip("/")
    raw = await request.read()
    try:
        body = json.loads(raw.decode("utf-8") or "{}")
    except json.JSONDecodeError:
        return web.Response(status=400, text="invalid json")

    cls = _classify(request, body)
    body = _ensure_priority(body, cls)

    # Refresh pressure from in-flight counters (proxy-local).
    inflight = request.app["inflight"]
    sb.update_queue_pressure(inflight["online"], inflight["offline"])
    tier = sb.get_metrics().tier

    if not sb.should_admit(cls, tier):
        sb.record_reject_offline()
        sb.save_state()
        return web.json_response(
            {
                "error": "slack_yield",
                "tier": tier,
                "class": cls,
                "message": "offline suppressed by SlackBatch tier>=1",
            },
            status=503,
            headers={"Retry-After": "5"},
        )

    sb.record_admit(cls)
    inflight[cls] = inflight.get(cls, 0) + 1
    path = request.path
    url = f"{backend}{path}"
    timeout = aiohttp.ClientTimeout(total=1800)
    try:
        async with request.app["session"].post(
            url,
            data=json.dumps(body),
            headers={
                "Content-Type": "application/json",
                **{
                    k: v
                    for k, v in request.headers.items()
                    if k.lower()
                    in ("authorization", "x-request-id", "user-agent")
                },
            },
            timeout=timeout,
        ) as resp:
            payload = await resp.read()
            return web.Response(
                body=payload,
                status=resp.status,
                headers={
                    "Content-Type": resp.headers.get(
                        "Content-Type", "application/json"
                    )
                },
            )
    except Exception as e:
        return web.json_response({"error": str(e)}, status=502)
    finally:
        inflight[cls] = max(0, inflight.get(cls, 1) - 1)
        sb.update_queue_pressure(inflight["online"], inflight["offline"])
        sb.save_state()


async def handle_models(request: web.Request) -> web.Response:
    backend = request.app["backend"].rstrip("/")
    async with request.app["session"].get(f"{backend}/v1/models") as resp:
        return web.Response(
            body=await resp.read(),
            status=resp.status,
            content_type=resp.content_type,
        )


async def handle_slack_get(_: web.Request) -> web.Response:
    sb.load_state()
    return web.json_response(sb.get_metrics().to_dict())


async def handle_yield(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        data = {}
    tier = int(data.get("tier", 0))
    reason = str(data.get("reason") or "mock_control_plane")
    m = sb.set_tier(tier, reason=reason)
    return web.json_response(m.to_dict())


async def on_start(app: web.Application) -> None:
    app["session"] = aiohttp.ClientSession()
    sb.reset_for_tests()
    # Re-apply enable after reset
    if os.environ.get("DSFORGE_SLACK_ENABLE", "0") == "1":
        sb.set_tier(0, reason="proxy_start")
    sb.save_state()


async def on_stop(app: web.Application) -> None:
    await app["session"].close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--listen", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8020)
    p.add_argument("--control-port", type=int, default=8021)
    p.add_argument("--backend", default="http://127.0.0.1:8010")
    args = p.parse_args()

    os.environ.setdefault("DSFORGE_SLACK_ENABLE", "0")

    app = web.Application()
    app["backend"] = args.backend
    app["inflight"] = {"online": 0, "offline": 0}
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/completions", handle_forward)
    app.router.add_post("/v1/chat/completions", handle_forward)
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)

    ctrl = web.Application()
    ctrl.router.add_get("/slack", handle_slack_get)
    ctrl.router.add_post("/yield", handle_yield)
    ctrl.router.add_get("/yield", handle_slack_get)

    async def run_both() -> None:
        runner = web.AppRunner(app)
        crunner = web.AppRunner(ctrl)
        await runner.setup()
        await crunner.setup()
        site = web.TCPSite(runner, args.listen, args.port)
        csite = web.TCPSite(crunner, args.listen, args.control_port)
        await site.start()
        await csite.start()
        print(
            f"[slack_proxy] forward :{args.port} -> {args.backend} "
            f"control :{args.control_port} enable={os.environ.get('DSFORGE_SLACK_ENABLE')}",
            flush=True,
        )
        while True:
            await asyncio.sleep(3600)

    asyncio.run(run_both())


if __name__ == "__main__":
    main()
