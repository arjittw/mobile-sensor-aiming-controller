"""HTTPS + WebSocket server (aiohttp) running in a background thread.

  GET  /              the phone web app (the Vite build in ../dist)
  WS   /ws/sensors    small JSON messages: orientation, motion, buttons, ping   (low latency path)
  GET  /game          the 2D shooter (server/game/index.html) - optional second client, see game_hub.py
  WS   /ws/game       aim / fire / touchpad events for the game page (server -> game)
  WS   /ws/video      binary: [u32 header_len][header json][jpeg]               (heavy path)
  GET  /api/configs         screen + marker configs from server/configs/ and the active selection
  POST /api/configs/active  {"screen": id, "marker": id}  -> activate (and remember) a setup
  GET  /api/calibration/status          live state of the chessboard calibration (poll ~6x/s)
  POST /api/calibration/start           {"board": <chessboard marker id>, "target": 30}
  POST /api/calibration/finish          stop collecting and calibrate with what we have
  POST /api/calibration/cancel          close the session (also used to dismiss a finished one)
  GET  /api/calibration/profiles        every camera profile file that already has intrinsics
  GET  /api/calibration/shot/{i}.jpg    thumbnail of accepted shot i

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

from calibration import summarize_profile
from game_hub import GameHub
from pipeline import RawFrame, SharedState

GAME_DIR = Path(__file__).resolve().parent / "game"


def build_app(state: SharedState, dist_dir: Path) -> web.Application:
    app = web.Application()
    hub = GameHub(state)

    async def start_pump(app_: web.Application) -> None:
        app_["aim_pump"] = asyncio.get_running_loop().create_task(hub.aim_pump())

    async def stop_pump(app_: web.Application) -> None:
        app_["aim_pump"].cancel()

    app.on_startup.append(start_pump)
    app.on_cleanup.append(stop_pump)

    async def ws_sensors(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        state.sensor_connected = True
        print(f"[net] sensors connected from {request.remote}")
        await hub.phone_joined(ws)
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
                elif k == "mouse":
                    await hub.set_mouse_enabled(bool(d.get("enabled")))
                elif k == "mouse_input":
                    mouse = state.engine.mouse if state.engine is not None else None
                    if mouse is None:
                        continue
                    action = d.get("action")
                    if action == "button" and d.get("button") in ("left", "right"):
                        mouse.button(bool(d.get("down")), button=d["button"])
                    elif action == "scroll":
                        try:
                            mouse.scroll(float(d.get("dy", 0)))
                        except (TypeError, ValueError):
                            continue
                    elif action == "type" and isinstance(d.get("text"), str):
                        mouse.type_text(d["text"])
                    elif action == "backspace":
                        try:
                            mouse.press_backspace(int(d.get("count", 0)))
                        except (TypeError, ValueError):
                            continue
                elif k == "btn":
                    name, down = d.get("name"), bool(d.get("down"))
                    state.last_button[name] = down
                    if name == "calibrate" and down and state.engine:
                        state.engine.calibrate()
                    elif name == "fire" and state.engine and state.engine.mouse:
                        state.engine.mouse.button(down)
                    if name == "fire":
                        await hub.on_fire(down)  # also shoots in /game, if one is open
                elif k == "pad":
                    await hub.on_pad(d)  # touchpad: arrow keys (mouse mode) or spaceship (game open)
                elif k == "hello":
                    state.sensors.client_info = d
                    print(f"[net] phone: {d.get('ua', '')[:90]}")
        finally:
            state.sensor_connected = False
            if state.engine is not None and state.engine.mouse is not None:
                state.engine.mouse.release()  # never leave the mouse button stuck down
            await hub.phone_left(ws)  # also lets go of arrow keys
            await hub.on_fire(False)
            print("[net] sensors disconnected")
        return ws

    async def ws_game(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        await hub.game_joined(ws)
        try:
            async for _ in ws:  # the game only listens; ignore anything it sends
                pass
        finally:
            await hub.game_left(ws)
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

    async def api_configs(_: web.Request) -> web.Response:
        """List the screen + marker config files (re-read from disk every time) and the active selection."""
        if state.configs is None:
            return web.json_response({"error": "config store not available"}, status=503)
        data = state.configs.describe()
        data["active"] = {**data["active"], **{k: v for k, v in state.active_ids().items() if v}}
        return web.json_response(data)

    async def api_set_active(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            state.apply_setup(body.get("screen"), body.get("marker"))
        except ValueError as e:  # bad JSON body, missing/invalid config file
            return web.json_response({"error": str(e)}, status=400)
        return web.json_response({"active": state.active_ids()})

    # ---- chessboard intrinsics calibration (calibration.py)
    def _cal():
        if state.calibrator is None:
            raise web.HTTPServiceUnavailable(text="calibration not available")
        return state.calibrator

    async def api_cal_status(_: web.Request) -> web.Response:
        return web.json_response(_cal().status())

    async def api_cal_start(request: web.Request) -> web.Response:
        cal = _cal()
        try:
            body = await request.json() if request.can_read_body else {}
            if state.configs is None:
                raise ValueError("config store not available")
            if not state.video_connected:
                raise ValueError("The phone's video is not connected yet - start the camera first.")
            cal.start(state.configs.load_marker(body.get("board")), body.get("target"))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        return web.json_response(cal.status())

    async def api_cal_finish(_: web.Request) -> web.Response:
        try:
            _cal().finish()
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        return web.json_response({"ok": True})

    async def api_cal_cancel(_: web.Request) -> web.Response:
        _cal().cancel()
        return web.json_response({"ok": True})

    async def api_cal_profiles(_: web.Request) -> web.Response:
        out = []
        if state.profiles is not None:
            for key in state.profiles.list_keys():
                summ = summarize_profile(state.profiles.load(key))
                if summ:
                    summ["key"] = key
                    out.append(summ)
        return web.json_response({"profiles": out})

    async def api_cal_shot(request: web.Request) -> web.Response:
        try:
            i = int(request.match_info["i"])
        except ValueError:
            raise web.HTTPNotFound()
        jpg = _cal().thumb(i)
        if not jpg:
            raise web.HTTPNotFound()
        return web.Response(body=jpg, content_type="image/jpeg")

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

    async def game_page(_: web.Request) -> web.StreamResponse:
        f = GAME_DIR / "index.html"
        if not f.exists():
            return web.Response(status=404, text="server/game/index.html is missing")
        return web.FileResponse(f)

    app.middlewares.append(no_cache)
    app.router.add_get("/ws/game", ws_game)
    app.router.add_get("/game", game_page)
    app.router.add_get("/game/", game_page)
    app.router.add_get("/ws/sensors", ws_sensors)
    app.router.add_get("/ws/video", ws_video)
    app.router.add_get("/api/configs", api_configs)
    app.router.add_post("/api/configs/active", api_set_active)
    app.router.add_get("/api/calibration/status", api_cal_status)
    app.router.add_post("/api/calibration/start", api_cal_start)
    app.router.add_post("/api/calibration/finish", api_cal_finish)
    app.router.add_post("/api/calibration/cancel", api_cal_cancel)
    app.router.add_get("/api/calibration/profiles", api_cal_profiles)
    app.router.add_get(r"/api/calibration/shot/{i:\d+}.jpg", api_cal_shot)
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
