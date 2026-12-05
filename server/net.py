"""HTTPS + WebSocket server (aiohttp) running in a background thread.

  GET  /              the phone web app (the Vite build in ../dist)
  WS   /ws/sensors    small JSON messages: orientation, motion, buttons, ping   (low latency path)
  WS   /ws/video      binary: [u32 header_len][header json][jpeg]               (heavy path)

Sensors and video are DIFFERENT TCP connections handled by independent coroutines, so a slow
video frame can't sit in front of an orientation sample. The video handler only does a memcpy
(no JPEG decoding) - decoding happens in the GUI thread, which always takes the newest frame only.
"""
from __future__ import annotations

import asyncio
import json
import struct
import threading
import time
from pathlib import Path

from aiohttp import WSMsgType, web

from pipeline import RawFrame, SharedState


def build_app(state: SharedState, dist_dir: Path) -> web.Application:
    app = web.Application()

    async def ws_sensors(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        state.sensor_connected = True
        print(f"[net] sensors connected from {request.remote}")
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                recv_ms = time.time() * 1000.0
                try:
                    d = json.loads(msg.data)
                except ValueError:
                    continue
                k = d.get("k")
                if k == "o":
                    q = state.sensors.add_orientation(d["t"], d["q"], recv_ms, d.get("src", ""))
                    if state.engine is not None:
                        state.engine.on_orientation(q)  # aim + mouse update, per sample
                elif k == "m":
                    state.sensors.add_motion(d)
                elif k == "ping":
                    await ws.send_str(json.dumps({"k": "pong", "t": d["t"], "s": recv_ms}))
                elif k == "btn":
                    name, down = d.get("name"), bool(d.get("down"))
                    state.last_button[name] = down
                    if name == "calibrate" and down and state.engine:
                        state.engine.calibrate()
                    elif name == "fire" and state.engine and state.engine.mouse:
                        state.engine.mouse.button(down)
                elif k == "hello":
                    state.sensors.client_info = d
                    print(f"[net] phone: {d.get('ua', '')[:90]}")
        finally:
            state.sensor_connected = False
            print("[net] sensors disconnected")
        return ws

    async def ws_video(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=16 * 1024 * 1024)
        await ws.prepare(request)
        state.video_connected = True
        print(f"[net] video connected from {request.remote}")
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:  # sent once per connection: which camera is this?
                    try:
                        d = json.loads(msg.data)
                    except ValueError:
                        continue
                    if d.get("k") == "hello":
                        state.set_camera(d)
                    continue
                if msg.type != WSMsgType.BINARY:
                    continue
                recv_ms = time.time() * 1000.0
                data: bytes = msg.data
                (hlen,) = struct.unpack_from(">I", data, 0)
                h = json.loads(data[4 : 4 + hlen])
                state.put_frame(
                    RawFrame(
                        id=h["id"],
                        t_phone_ms=h["t"],
                        recv_ms=recv_ms,
                        width=h["w"],
                        height=h["h"],
                        screen_angle=h.get("a", 0),
                        jpeg=data[4 + hlen :],
                    )
                )
        finally:
            state.video_connected = False
            print("[net] video disconnected")
        return ws

    @web.middleware
    async def no_cache(request: web.Request, handler):
        resp = await handler(request)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    async def index(_: web.Request) -> web.StreamResponse:
        f = dist_dir / "index.html"
        if not f.exists():
            return web.Response(
                status=404,
                text="dist/index.html not found. Run `npm install && npm run build` in the project root first.",
            )
        return web.FileResponse(f)

    app.middlewares.append(no_cache)
    app.router.add_get("/ws/sensors", ws_sensors)
    app.router.add_get("/ws/video", ws_video)
    app.router.add_get("/", index)
    if dist_dir.exists():
        app.router.add_static("/", dist_dir, show_index=False)
    return app


def start_server_thread(state: SharedState, dist_dir: Path, host: str, port: int, ssl_ctx) -> threading.Thread:
    ready = threading.Event()

    def runner() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        app = build_app(state, dist_dir)
        app_runner = web.AppRunner(app)
        loop.run_until_complete(app_runner.setup())
        site = web.TCPSite(app_runner, host, port, ssl_context=ssl_ctx)
        loop.run_until_complete(site.start())
        ready.set()
        loop.run_forever()

    t = threading.Thread(target=runner, name="net", daemon=True)
    t.start()
    ready.wait(10)
    return t
