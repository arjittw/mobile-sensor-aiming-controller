"""One calibration profile per camera, stored as JSON in server/calibration/<camera-key>.json.

The phone sends the camera name (+ zoom, resolution) once when the video socket opens; the server turns
that into a key, loads the matching profile and saves new calibrations back into the same file.

Profile fields:
    name, key, zoom, width, height   - which camera / mode this belongs to
    yaw_offset_deg                   - aim calibration (the `c` key / Calibrate button), None = never calibrated
    camera_matrix, dist_coeffs       - lens intrinsics for solvePnP (None until you calibrate them)
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Optional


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
