"""Tiny fan-out hub between the phone (/ws/sensors) and any open game page (/ws/game).

The phone keeps controlling the mouse exactly as before. If somebody ALSO opens https://<pc>:8443/game,
that page connects to /ws/game and additionally receives:

  {"k":"hello","phone":bool}                      once, right after connecting
  {"k":"phone","connected":bool}                  phone (dis)connected
  {"k":"aim","x":0..1,"y":0..1,"on":bool}         where the phone points, as a fraction of the screen (~60 Hz, only on change)
  {"k":"fire","down":bool}                        FIRE button
  {"k":"pad","e":"down|move|up|tap","x":-1..1,"y":-1..1,"dx":px,"dy":px}   touchpad (x,y = stick vector, dx,dy = drag delta)

and the phone is told whether a game is open ({"k":"mode","game":bool}) so its touchpad can label itself.

Touchpad routing:   game open  -> sent to the game (moves the spaceship), arrow keys are NOT pressed
                    no game    -> "mouse mode": the stick vector is turned into held arrow keys
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

from aiohttp import web

from pipeline import SharedState

AIM_HZ = 60.0
STICK_THRESHOLD = 0.35  # stick deflection (0..1) from which an arrow key is held
PAD_TIMEOUT_S = 0.8  # the phone repeats a held stick every ~120 ms; silence this long = lost "up" -> let go of the keys


class GameHub:
    def __init__(self, state: SharedState) -> None:
        self.state = state
        self.games: set[web.WebSocketResponse] = set()
        self.phones: set[web.WebSocketResponse] = set()
        self._last_aim: Optional[tuple[float, float, bool]] = None
        self._keys_since: Optional[float] = None  # time of the last stick event while arrow keys may be held

    # ------------------------------------------------------------------ helpers
    @property
    def game_open(self) -> bool:
        return bool(self.games)

    def _mouse(self):
        eng = self.state.engine
        return eng.mouse if eng is not None else None

    def mouse_status(self) -> dict:
        mouse = self._mouse()
        return {"k": "mouse", "available": mouse is not None, "enabled": bool(mouse and mouse.enabled)}

    async def set_mouse_enabled(self, enabled: bool) -> None:
        mouse = self._mouse()
        if mouse is not None:
            mouse.enabled = enabled
        await self.to_phones(self.mouse_status())

    async def _send(self, ws: web.WebSocketResponse, text: str) -> None:
        try:
            await ws.send_str(text)
        except Exception:
            pass  # a dying socket is cleaned up by its own handler

    async def to_games(self, msg: dict) -> None:
        if not self.games:
            return
        text = json.dumps(msg, separators=(",", ":"))
        await asyncio.gather(*(self._send(ws, text) for ws in list(self.games)))

    async def to_phones(self, msg: dict) -> None:
        if not self.phones:
            return
        text = json.dumps(msg, separators=(",", ":"))
        await asyncio.gather(*(self._send(ws, text) for ws in list(self.phones)))

    # ------------------------------------------------------------------ connections
    async def phone_joined(self, ws: web.WebSocketResponse) -> None:
        self.phones.add(ws)
        await self._send(ws, json.dumps({"k": "mode", "game": self.game_open}))
        await self._send(ws, json.dumps(self.mouse_status()))
        await self.to_games({"k": "phone", "connected": True})

    async def phone_left(self, ws: web.WebSocketResponse) -> None:
        self.phones.discard(ws)
        mouse = self._mouse()
        if mouse is not None:
            mouse.release_keys()
        if not self.phones:
            await self.to_games({"k": "phone", "connected": False})

    async def game_joined(self, ws: web.WebSocketResponse) -> None:
        self.games.add(ws)
        self._last_aim = None
        mouse = self._mouse()
        if mouse is not None:
            mouse.release_keys()  # the pad now steers the ship, not the keyboard
        await self._send(ws, json.dumps({"k": "hello", "phone": bool(self.phones)}))
        await self.to_phones({"k": "mode", "game": True})
        print(f"[game] page connected ({len(self.games)} open)")

    async def game_left(self, ws: web.WebSocketResponse) -> None:
        self.games.discard(ws)
        await self.to_phones({"k": "mode", "game": self.game_open})
        print(f"[game] page disconnected ({len(self.games)} open)")

    # ------------------------------------------------------------------ phone events
    async def on_fire(self, down: bool) -> None:
        await self.to_games({"k": "fire", "down": down})

    async def on_pad(self, d: dict) -> None:
        e = d.get("e")
        try:
            x = max(-1.0, min(1.0, float(d.get("x", 0.0))))
            y = max(-1.0, min(1.0, float(d.get("y", 0.0))))
            dx, dy = float(d.get("dx", 0.0)), float(d.get("dy", 0.0))
        except (TypeError, ValueError):
            return
        if e not in ("down", "move", "up", "tap"):
            return

        if self.game_open:
            await self.to_games({"k": "pad", "e": e, "x": x, "y": y, "dx": dx, "dy": dy})
            return

        # mouse mode: stick -> arrow keys (screen y grows downwards: y < 0 = up)
        mouse = self._mouse()
        if mouse is None:
            return
        if e == "move":
            t = STICK_THRESHOLD
            mouse.set_keys(left=x < -t, right=x > t, up=y < -t, down=y > t)
            self._keys_since = time.time()
        else:
            mouse.release_keys()
            self._keys_since = None

    # ------------------------------------------------------------------ aim pump
    def _aim(self) -> Optional[tuple[float, float, bool]]:
        eng = self.state.engine
        if eng is None:
            return None
        st = eng.state
        if st.hit_px is None or not eng.screen.px_w or not eng.screen.px_h:
            return None
        x = min(max(st.hit_px[0] / eng.screen.px_w, 0.0), 1.0)
        y = min(max(st.hit_px[1] / eng.screen.px_h, 0.0), 1.0)
        return round(x, 4), round(y, 4), bool(st.on_screen)

    async def aim_pump(self) -> None:
        """Runs for the lifetime of the server: ~60 Hz, only sends when somebody listens and the aim changed."""
        period = 1.0 / AIM_HZ
        while True:
            await asyncio.sleep(period)
            if self._keys_since is not None and time.time() - self._keys_since > PAD_TIMEOUT_S:
                self._keys_since = None
                mouse = self._mouse()
                if mouse is not None:
                    mouse.release_keys()
            if not self.games:
                continue
            aim = self._aim()
            if aim is None or aim == self._last_aim:
                continue
            self._last_aim = aim
            await self.to_games({"k": "aim", "x": aim[0], "y": aim[1], "on": aim[2], "t": time.time()})
