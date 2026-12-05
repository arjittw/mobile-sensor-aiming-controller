"""Hand-edited setup files: one JSON per physical screen and one per calibration marker.

    server/configs/
        screens/<id>.json      monitor.json, tv.json, ...      (physical size, resolution, mounting height)
        markers/<id>.json      aruco_20cm.json, chessboard_9x6.json, ...   (what is printed + where it lies)
        active.json            which screen + marker are selected (written when you pick one on the phone)

The file name (without .json) is the id. The folder is re-read on every request, so you can edit or add
files while the server is running and just hit "refresh" on the phone.

All lengths are METRES, all angles DEGREES. World frame ("H-frame", same as pipeline.py):
    origin = centre of the screen's active area, +X = screen right, +Y = into the screen (the user stands at
    Y < 0, i.e. in front of it), +Z = up.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

KINDS = ("screens", "markers")
MARKER_TYPES = ("aruco", "chessboard")


# --------------------------------------------------------------------------- data
@dataclass
class ScreenSpec:
    id: str
    name: str
    width_m: float  # active (lit) area, not the bezel
    height_m: float
    px_w: Optional[int] = None  # None -> auto-detect (primary display)
    px_h: Optional[int] = None
    origin_px: tuple[int, int] = (0, 0)  # top-left of this display inside the OS desktop (2nd display: e.g. [1920, 0])
    bottom_height_m: float = 1.0  # floor -> bottom edge of the LIT area (what you measure with a tape)
    default_phone_pos_m: tuple[float, float, float] = (0.0, -2.0, -0.2)  # fallback until vision works (H-frame)
    notes: str = ""

    @property
    def center_height_m(self) -> float:
        """Floor -> middle of the picture. Derived: you never have to measure or type it."""
        return self.bottom_height_m + self.height_m / 2.0


@dataclass
class MarkerSpec:
    id: str
    name: str
    type: str  # "aruco" | "chessboard"
    # --- what is printed
    dictionary: str = "DICT_4X4_50"  # aruco
    marker_id: int = 0  # aruco
    marker_size_m: float = 0.0  # aruco: side of the BLACK square (not the white border)
    inner_corners: tuple[int, int] = (9, 6)  # chessboard: inner corners (cols, rows), NOT squares
    square_size_m: float = 0.0  # chessboard: side of one square
    # --- where it lies (always flat on the floor, relative to the screen)
    distance_from_screen_m: float = 2.0  # measured perpendicular to the screen plane, to the marker CENTRE
    offset_right_m: float = 0.0  # sideways from the screen centre line, + = right as seen from the user
    height_above_floor_m: float = 0.0  # e.g. paper thickness / board on a stand
    rotation_deg: float = 0.0  # 0 = the marker's "up" edge points towards the screen; + = counter-clockwise from above
    notes: str = ""


# --------------------------------------------------------------------------- parsing / validation
def _num(d: dict, key: str, default: Any = None, *, positive: bool = False) -> float:
    v = d.get(key, default)
    if v is None:
        raise ValueError(f"missing '{key}'")
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number") from None
    if positive and v <= 0:
        raise ValueError(f"'{key}' must be > 0")
    return v


def _vec(d: dict, key: str, n: int, default: Any) -> tuple:
    v = d.get(key, default)
    if v is None:
        raise ValueError(f"missing '{key}'")
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError(f"'{key}' must be a list of {n} numbers")
    try:
        return tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a list of {n} numbers") from None


def parse_screen(id: str, d: dict) -> ScreenSpec:
    px_w = px_h = None
    if d.get("resolution_px") is not None:
        px_w, px_h = (int(v) for v in _vec(d, "resolution_px", 2, None))
        if px_w <= 0 or px_h <= 0:
            raise ValueError("'resolution_px' must be positive")
    ox, oy = (int(v) for v in _vec(d, "origin_px", 2, (0, 0)))
    height_m = _num(d, "height_m", positive=True)
    if d.get("bottom_height_m") is not None:
        bottom = _num(d, "bottom_height_m")
        if bottom < 0:
            raise ValueError("'bottom_height_m' must be >= 0")
    elif d.get("center_height_m") is not None:  # legacy files: convert centre -> bottom edge
        bottom = _num(d, "center_height_m") - height_m / 2.0
    else:
        raise ValueError("missing 'bottom_height_m' (floor to the bottom edge of the lit area)")
    return ScreenSpec(
        id=id,
        name=str(d.get("name") or id),
        width_m=_num(d, "width_m", positive=True),
        height_m=height_m,
        px_w=px_w,
        px_h=px_h,
        origin_px=(ox, oy),
        bottom_height_m=bottom,
        default_phone_pos_m=_vec(d, "default_phone_pos_m", 3, (0.0, -2.0, -0.2)),  # type: ignore[arg-type]
        notes=str(d.get("notes", "")),
    )


def parse_marker(id: str, d: dict) -> MarkerSpec:
    typ = str(d.get("type", "")).lower()
    if typ not in MARKER_TYPES:
        raise ValueError(f"'type' must be one of {MARKER_TYPES}")
    m = MarkerSpec(
        id=id,
        name=str(d.get("name") or id),
        type=typ,
        distance_from_screen_m=_num(d, "distance_from_screen_m", positive=True),
        offset_right_m=_num(d, "offset_right_m", 0.0),
        height_above_floor_m=_num(d, "height_above_floor_m", 0.0),
        rotation_deg=_num(d, "rotation_deg", 0.0),
        notes=str(d.get("notes", "")),
    )
    if typ == "aruco":
        m.dictionary = str(d.get("dictionary", "DICT_4X4_50"))
        if not m.dictionary.startswith("DICT_"):
            raise ValueError("'dictionary' must be an OpenCV name like DICT_4X4_50")
        m.marker_id = int(_num(d, "marker_id", 0))
        m.marker_size_m = _num(d, "marker_size_m", positive=True)
    else:
        cols, rows = (int(v) for v in _vec(d, "inner_corners", 2, None))
        if cols < 3 or rows < 3:
            raise ValueError("'inner_corners' must be at least [3, 3]")
        m.inner_corners = (cols, rows)
        m.square_size_m = _num(d, "square_size_m", positive=True)
    return m


def marker_position_h(marker: MarkerSpec, screen: ScreenSpec) -> tuple[float, float, float]:
    """Marker centre in the H-frame. Z comes from the screen's mounting height, so switching monitor -> TV
    automatically moves a floor marker to the right height relative to the new screen centre."""
    return (
        marker.offset_right_m,
        -marker.distance_from_screen_m,
        -screen.center_height_m + marker.height_above_floor_m,
    )


def summarize_screen(s: ScreenSpec) -> str:
    res = f"{s.px_w}×{s.px_h}px" if s.px_w else "auto resolution"
    return (
        f"{s.width_m:.3f} × {s.height_m:.3f} m · {res} · bottom edge {s.bottom_height_m:.2f} m, "
        f"centre {s.center_height_m:.2f} m (auto) above floor"
    )


def summarize_marker(m: MarkerSpec) -> str:
    if m.type == "aruco":
        what = f"ArUco {m.dictionary.replace('DICT_', '')} id {m.marker_id} · {m.marker_size_m * 100:g} cm"
    else:
        what = f"Chessboard {m.inner_corners[0]}×{m.inner_corners[1]} corners · {m.square_size_m * 1000:g} mm squares"
    return f"{what} · {m.distance_from_screen_m:g} m from screen"


# --------------------------------------------------------------------------- store
class ConfigStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()
        for k in KINDS:
            (root / k).mkdir(parents=True, exist_ok=True)

    # ---- files
    def ids(self, kind: str) -> list[str]:
        return sorted(p.stem for p in (self.root / kind).glob("*.json"))

    def _read(self, kind: str, id: str) -> dict:
        path = self.root / kind / f"{id}.json"
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ValueError(f"file not found") from None
        except ValueError as e:
            raise ValueError(f"invalid JSON ({e})") from None
        if not isinstance(d, dict):
            raise ValueError("top level must be a JSON object")
        return d

    def load_screen(self, id: Optional[str]) -> ScreenSpec:
        if not id:
            raise ValueError("no screen config selected (add a file to configs/screens/)")
        try:
            return parse_screen(id, self._read("screens", id))
        except ValueError as e:
            raise ValueError(f"screens/{id}.json: {e}") from None

    def load_marker(self, id: Optional[str]) -> MarkerSpec:
        if not id:
            raise ValueError("no marker config selected (add a file to configs/markers/)")
        try:
            return parse_marker(id, self._read("markers", id))
        except ValueError as e:
            raise ValueError(f"markers/{id}.json: {e}") from None

    # ---- selection
    def get_active(self) -> dict[str, Optional[str]]:
        """Stored selection; falls back to the first VALID file of each kind if the stored one is gone/broken."""
        with self._lock:
            try:
                stored = json.loads((self.root / "active.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stored = {}
        if not isinstance(stored, dict):
            stored = {}
        out: dict[str, Optional[str]] = {}
        for kind, loader in (("screens", self.load_screen), ("markers", self.load_marker)):
            key = kind[:-1]
            chosen = None
            for cand in [stored.get(key), *self.ids(kind)]:
                if not cand:
                    continue
                try:
                    loader(cand)
                    chosen = cand
                    break
                except ValueError:
                    continue
            out[key] = chosen
        return out

    def set_active(self, screen: str, marker: str) -> None:
        with self._lock:
            (self.root / "active.json").write_text(
                json.dumps({"screen": screen, "marker": marker}, indent=2), encoding="utf-8"
            )

    # ---- for the phone
    def describe(self) -> dict:
        """Everything the phone needs to render the pickers. Broken files are listed with an 'error' so you can fix them."""
        items: dict[str, list[dict]] = {"screens": [], "markers": []}
        for id in self.ids("screens"):
            try:
                s = self.load_screen(id)
                items["screens"].append({"id": id, "name": s.name, "summary": summarize_screen(s), "notes": s.notes})
            except ValueError as e:
                items["screens"].append({"id": id, "name": id, "error": str(e)})
        for id in self.ids("markers"):
            try:
                m = self.load_marker(id)
                items["markers"].append(
                    {"id": id, "name": m.name, "type": m.type, "summary": summarize_marker(m), "notes": m.notes}
                )
            except ValueError as e:
                items["markers"].append({"id": id, "name": id, "error": str(e)})
        return {**items, "active": self.get_active()}
