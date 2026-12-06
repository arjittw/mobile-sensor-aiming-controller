"""End-to-end check of the /game plumbing (no phone, no screen, no pyautogui needed).

    python tests/game_sim.py

Starts the real aiohttp app from net.py with a fake aim engine + fake mouse, then plays "phone" and "game page".
"""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import aiohttp  # noqa: E402
from aiohttp import web  # noqa: E402

import game_hub  # noqa: E402
from net import build_app  # noqa: E402
from pipeline import SharedState  # noqa: E402


class FakeMouse:
    def __init__(self):
        self.log = []
        self.enabled = False

    def button(self, down, button="left"):
        self.log.append(("btn", down) if button == "left" else ("btn", button, down))

    def release(self):
        self.log.append(("release",))

    def scroll(self, dy):
        self.log.append(("scroll", dy))

    def type_text(self, text):
        self.log.append(("type", text))

    def press_backspace(self, count):
        self.log.append(("backspace", count))

    def set_keys(self, left, right, up, down):
        self.log.append(("keys", left, right, up, down))

    def release_keys(self):
        self.log.append(("release_keys",))


async def recv_until(ws, kind, timeout=2.0):
    end = asyncio.get_event_loop().time() + timeout
    while True:
        m = await asyncio.wait_for(ws.receive(), max(0.01, end - asyncio.get_event_loop().time()))
        d = json.loads(m.data)
        if d.get("k") == kind:
            return d


async def main():
    game_hub.PAD_TIMEOUT_S = 0.3
    state = SharedState()
    mouse = FakeMouse()
    state.engine = SimpleNamespace(
        mouse=mouse,
        screen=SimpleNamespace(px_w=1000, px_h=500),
        state=SimpleNamespace(hit_px=(250.0, 250.0), on_screen=True),
        on_orientation=lambda q: None,
        calibrate=lambda: None,
    )
    runner = web.AppRunner(build_app(state, Path("/nonexistent")))
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 18443)
    await site.start()
    base = "http://127.0.0.1:18443"

    async with aiohttp.ClientSession() as s:
        r = await s.get(base + "/game")
        html = await r.text()
        assert r.status == 200 and "AimLink Arcade" in html, r.status

        phone = await s.ws_connect(base + "/ws/sensors")
        assert (await recv_until(phone, "mode"))["game"] is False
        mouse_status = await recv_until(phone, "mouse")
        assert mouse_status["available"] is True and mouse_status["enabled"] is False

        await phone.send_json({"k": "mouse", "enabled": True})
        mouse_status = await recv_until(phone, "mouse")
        assert mouse.enabled is True and mouse_status["enabled"] is True
        await phone.send_json({"k": "mouse_input", "action": "button", "button": "right", "down": True})
        await phone.send_json({"k": "mouse_input", "action": "button", "button": "right", "down": False})
        await phone.send_json({"k": "mouse_input", "action": "scroll", "dy": -24})
        await phone.send_json({"k": "mouse_input", "action": "type", "text": "hello"})
        await phone.send_json({"k": "mouse_input", "action": "backspace", "count": 2})
        await asyncio.sleep(0.05)
        assert ("btn", "right", True) in mouse.log and ("btn", "right", False) in mouse.log
        assert ("scroll", -24.0) in mouse.log
        assert ("type", "hello") in mouse.log and ("backspace", 2) in mouse.log
        await phone.send_json({"k": "mouse", "enabled": False})
        mouse_status = await recv_until(phone, "mouse")
        assert mouse.enabled is False and mouse_status["enabled"] is False

        # ---- mouse mode: stick -> arrow keys
        await phone.send_json({"k": "pad", "e": "down", "x": 0, "y": 0, "dx": 0, "dy": 0})
        await phone.send_json({"k": "pad", "e": "move", "x": -0.9, "y": -0.5, "dx": 0, "dy": 0})
        await asyncio.sleep(0.1)
        assert ("keys", True, False, True, False) in mouse.log, mouse.log
        await phone.send_json({"k": "pad", "e": "move", "x": 0.1, "y": 0.8, "dx": 0, "dy": 0})
        await asyncio.sleep(0.1)
        assert ("keys", False, False, False, True) in mouse.log, mouse.log
        # watchdog: no more events -> keys are released on their own
        mouse.log.clear()
        await asyncio.sleep(0.6)
        assert ("release_keys",) in mouse.log, mouse.log
        print("mouse mode (arrow keys + watchdog): ok")

        # ---- open the game
        game = await s.ws_connect(base + "/ws/game")
        hello = await recv_until(game, "hello")
        assert hello["phone"] is True
        assert (await recv_until(phone, "mode"))["game"] is True
        aim = await recv_until(game, "aim")
        assert (aim["x"], aim["y"], aim["on"]) == (0.25, 0.5, True), aim
        print("game connect + aim stream: ok")

        # ---- game mode: fire + pad go to the game, NOT to the keyboard
        mouse.log.clear()
        await phone.send_json({"k": "btn", "name": "fire", "down": True})
        assert (await recv_until(game, "fire"))["down"] is True
        await phone.send_json({"k": "pad", "e": "move", "x": 0.7, "y": -0.2, "dx": 3, "dy": 1})
        pad = await recv_until(game, "pad")
        assert pad["e"] == "move" and pad["x"] == 0.7 and pad["y"] == -0.2, pad
        await phone.send_json({"k": "pad", "e": "tap", "x": 0, "y": 0, "dx": 0, "dy": 0})
        assert (await recv_until(game, "pad"))["e"] == "tap"
        assert ("btn", True) in mouse.log  # the mouse still clicks as before
        assert not any(m[0] == "keys" for m in mouse.log), mouse.log
        print("game mode routing: ok")

        # ---- game closes -> back to mouse mode
        await game.close()
        assert (await recv_until(phone, "mode"))["game"] is False
        print("game close -> mouse mode: ok")

        await phone.close()
    await runner.cleanup()
    print("ALL OK")


asyncio.run(main())
