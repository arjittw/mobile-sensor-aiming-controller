"""Time-indexed buffer of phone sensor samples.

All timestamps are the PHONE's clock (epoch milliseconds). Video frames carry the same clock,
so `orientation_at(frame.t)` gives the orientation at the exact instant the frame was captured,
no matter how much the video was delayed on the way here.
"""
from __future__ import annotations

import bisect
import threading
import time
from collections import deque
from typing import Optional

import numpy as np


def slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0.0:  # shortest path
        q1 = -q1
        d = -d
    if d > 0.9995:
        r = q0 + u * (q1 - q0)
        return r / np.linalg.norm(r)
    th = np.arccos(d)
    s = np.sin(th)
    return (np.sin((1 - u) * th) * q0 + np.sin(u * th) * q1) / s


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """q = [x, y, z, w] (device -> earth rotation, W3C Generic Sensor convention)."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class SensorBuffer:
    def __init__(self, maxlen: int = 2000):
        self._lock = threading.Lock()
        self._t: deque[float] = deque(maxlen=maxlen)
        self._q: deque[np.ndarray] = deque(maxlen=maxlen)
        self._offsets: deque[float] = deque(maxlen=300)  # recv_server_ms - t_phone_ms
        self._rate_times: deque[float] = deque(maxlen=200)
        self.last_motion: Optional[dict] = None
        self.source: str = "-"
        self.client_info: dict = {}

    # ------------------------------------------------------------------ write
    def add_orientation(self, t_phone_ms: float, q_xyzw, recv_ms: Optional[float] = None, src: str = "") -> np.ndarray:
        recv_ms = time.time() * 1000.0 if recv_ms is None else recv_ms
        q = np.asarray(q_xyzw, dtype=np.float64)
        n = np.linalg.norm(q)
        if n == 0:
            return np.array([0.0, 0.0, 0.0, 1.0])
        q = q / n
        with self._lock:
            if self._t and t_phone_ms <= self._t[-1]:
                return q  # drop duplicates / out-of-order
            self._t.append(t_phone_ms)
            self._q.append(q)
            self._offsets.append(recv_ms - t_phone_ms)
            self._rate_times.append(recv_ms)
            if src:
                self.source = src
        return q

    def add_motion(self, msg: dict) -> None:
        self.last_motion = msg

    # ------------------------------------------------------------------- read
    def latest(self) -> Optional[tuple[float, np.ndarray]]:
        with self._lock:
            if not self._t:
                return None
            return self._t[-1], self._q[-1]

    def orientation_at(self, t_phone_ms: float) -> Optional[np.ndarray]:
        """Interpolated orientation at a phone timestamp (clamped to the buffered range)."""
        with self._lock:
            if not self._t:
                return None
            ts = list(self._t)
            qs = list(self._q)
        i = bisect.bisect_left(ts, t_phone_ms)
        if i <= 0:
            return qs[0]
        if i >= len(ts):
            return qs[-1]
        t0, t1 = ts[i - 1], ts[i]
        u = (t_phone_ms - t0) / (t1 - t0) if t1 > t0 else 0.0
        return slerp(qs[i - 1], qs[i], u)

    def clock_offset_ms(self) -> Optional[float]:
        """Estimated (server_clock - phone_clock). The minimum of recv-t is the sample that had the
        smallest network delay, so latency ~= (recv - t) - offset."""
        with self._lock:
            return min(self._offsets) if self._offsets else None

    def rate_hz(self) -> float:
        with self._lock:
            if len(self._rate_times) < 2:
                return 0.0
            span = (self._rate_times[-1] - self._rate_times[0]) / 1000.0
            if time.time() * 1000.0 - self._rate_times[-1] > 1500:
                return 0.0
            return (len(self._rate_times) - 1) / span if span > 0 else 0.0
