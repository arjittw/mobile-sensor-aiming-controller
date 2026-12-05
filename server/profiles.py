"""One calibration profile per camera, stored as JSON in server/calibration/<camera-key>.json.

The phone sends the camera name (+ zoom, resolution) once when the video socket opens; the server turns
that into a key, loads the matching profile and saves new calibrations back into the same file.

Profile fields:
    name, key, zoom, width, height   - which camera / mode this belongs to
    yaw_offset_deg                   - aim calibration (the `c` key / Calibrate button), None = never calibrated
    camera_matrix, dist_coeffs       - lens intrinsics for solvePnP (None until you calibrate them)
    calibration                      - how they were made: date, rms (px), rating, views, image_size, board
                                       (written by calibration.py; the "Calibrate" screen of the phone app)
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np


def camera_key(name: str, zoom: float = 1.0) -> str:
    """'camera2 0, facing back' + zoom 0.5 -> 'camera2_0_facing_back_z0.5'  (zoom changes the lens, so it gets its own profile)."""
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "camera").lower()).strip("_") or "camera"
    z = f"_z{zoom:g}" if abs(zoom - 1.0) > 1e-3 else ""
    return slug + z


class CameraProfiles:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        return self.folder / f"{key}.json"

    def load(self, key: str) -> Optional[dict]:
        with self._lock:
            try:
                return json.loads(self._path(key).read_text())
            except (OSError, ValueError):
                return None

    def update(self, key: str, **fields) -> dict:
        """Merge `fields` into the profile for `key` (creating it if needed) and write it to disk."""
        with self._lock:
            try:
                prof = json.loads(self._path(key).read_text())
            except (OSError, ValueError):
                prof = {"key": key, "yaw_offset_deg": None, "camera_matrix": None, "dist_coeffs": None}
            prof.update(fields)
            self._path(key).write_text(json.dumps(prof, indent=2))
            return prof

    def list_keys(self) -> list[str]:
        return sorted(p.stem for p in self.folder.glob("*.json"))


def intrinsics_for(profile: Optional[dict], width: int, height: int) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(camera_matrix, dist_coeffs) of a profile for a stream of width x height, or (None, None).

    Intrinsics belong to the resolution they were calibrated at. If the stream has the same aspect ratio but a
    different size (e.g. 640x480 vs 1280x960) the matrix is scaled; a different aspect ratio (crop) is refused.
    """
    if not profile or not profile.get("camera_matrix"):
        return None, None
    K = np.array(profile["camera_matrix"], dtype=float)
    d = np.array(profile["dist_coeffs"], dtype=float) if profile.get("dist_coeffs") else None
    cw, ch = ((profile.get("calibration") or {}).get("image_size")) or (profile.get("width"), profile.get("height"))
    if not (cw and ch and width and height) or (cw, ch) == (width, height):
        return K, d
    if abs(cw / ch - width / height) > 0.02:
        print(f"[camera] profile was calibrated at {cw}x{ch}, stream is {width}x{height} (different aspect) - intrinsics ignored")
        return None, None
    s = width / cw
    K[0] *= s
    K[1] *= s
    return K, d
