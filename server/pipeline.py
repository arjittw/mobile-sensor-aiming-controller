"""Everything that happens AFTER the data arrives from the phone.

    ┌────────────────┐   position (slow, ~10-30 Hz, delayed)    ┌────────────┐
    │ VisionTracker  │ ───────────────────────────────────────▶ │            │
    │ (ArUco/chess)  │                                          │ AimEngine  │──▶ MouseDriver
    └────────────────┘                                          │            │      (120 Hz thread)
    orientation (fast, 60+ Hz, not affected by video lag)  ───▶ │            │
                                                                └────────────┘

World frame used for all geometry (metres), "H-frame":
    origin  = centre of the PC screen
    +X      = screen right
    +Y      = away from the user, INTO the screen   (user stands at Y < 0)
    +Z      = up
    screen plane is Y = 0.  Floor marker lives at some (mx, my<0, mz<0) you measured.

Phone orientation from the sensor is device->earth (ENU: x East, y North, z Up). We assume the
screen is vertical and treat ENU as H-frame rotated about Z by `yaw_offset` (found by calibration).
The phone points along its own +Y axis (the TOP EDGE, like a remote / laser pointer), so the back camera
(-Z) looks DOWN at the floor while aiming.

>>> Places you will want to edit are marked with  TODO.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from config_store import ConfigStore, MarkerSpec, ScreenSpec, marker_position_h
from profiles import CameraProfiles, camera_key
from sensor_buffer import SensorBuffer, quat_to_matrix

# Device-frame axis the user aims with: +Y = top edge of the phone. (Camera looks along -Z = floor.)
AIM_AXIS = np.array([0.0, 1.0, 0.0])


# --------------------------------------------------------------------------- shared data
@dataclass
class RawFrame:
    id: int
    t_phone_ms: float  # capture time, phone clock
    recv_ms: float  # server clock when the last byte arrived
    width: int
    height: int
    screen_angle: int
    jpeg: bytes


class SharedState:
    """Glue between the network thread (writes) and the main/GUI thread (reads)."""

    def __init__(self) -> None:
        self.sensors = SensorBuffer()
        self.engine: "AimEngine | None" = None
        self.frame_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[RawFrame] = None
        self.frames_received = 0
        self.frames_overwritten = 0  # frames that were replaced before the GUI consumed them
        self.video_connected = False
        self.sensor_connected = False
        self.last_button: dict[str, bool] = {}
        # --- per-camera calibration profiles
        self.profiles: Optional[CameraProfiles] = None
        self.camera: Optional[dict] = None  # last hello from the phone's video socket
        self.camera_key: Optional[str] = None
        self.profile: Optional[dict] = None  # profile of the active camera
        self.profile_version = 0  # bumped whenever the active profile changes (GUI thread polls this)
        # --- screen + marker setup (server/configs/*.json), selectable from the phone
        self.configs: Optional[ConfigStore] = None
        self.screen_spec: Optional[ScreenSpec] = None
        self.marker_spec: Optional[MarkerSpec] = None
        self.marker_pos_h: Optional[tuple[float, float, float]] = None  # marker centre in the H-frame
        self.config_version = 0  # bumped whenever screen/marker change (GUI thread polls this)
        self.overrides: dict = {}  # command-line overrides: width_m, height_m, px_w, px_h, default_position
        self.detect_px: Callable[[], tuple[int, int]] = lambda: (1920, 1080)
        # --- chessboard intrinsics calibration (calibration.py), fed with every incoming video frame
        self.calibrator = None  # type: ignore[assignment]  # calibration.Calibrator

    def active_ids(self) -> dict:
        return {
            "screen": self.screen_spec.id if self.screen_spec else None,
            "marker": self.marker_spec.id if self.marker_spec else None,
        }

    def apply_setup(self, screen_id: Optional[str] = None, marker_id: Optional[str] = None, persist: bool = True) -> None:
        """Activate a screen + marker config (None = keep the stored/current one). Raises ValueError with a readable
        message if a file is missing or invalid; in that case nothing is changed."""
        if self.configs is None:
            raise ValueError("config store not available")
        cur = self.active_ids()
        stored = self.configs.get_active()
        screen = self.configs.load_screen(screen_id or cur["screen"] or stored["screen"])
        marker = self.configs.load_marker(marker_id or cur["marker"] or stored["marker"])

        px_w, px_h = screen.px_w, screen.px_h
        if not (px_w and px_h):
            px_w, px_h = self.detect_px()
        ov = self.overrides
        cfg = ScreenConfig(
            width_m=ov.get("width_m") or screen.width_m,
            height_m=ov.get("height_m") or screen.height_m,
            px_w=ov.get("px_w") or px_w,
            px_h=ov.get("px_h") or px_h,
            origin_px=screen.origin_px,
            name=screen.name,
        )
        pos = ov.get("default_position") or screen.default_phone_pos_m
        if self.engine is not None:
            self.engine.set_screen(cfg, pos)
            if self.engine.mouse is not None:
                self.engine.mouse.set_geometry(cfg.px_w, cfg.px_h, cfg.origin_px)
        self.screen_spec, self.marker_spec = screen, marker
        self.marker_pos_h = marker_position_h(marker, screen)
        self.config_version += 1
        if persist:
            self.configs.set_active(screen.id, marker.id)
        print(f"[setup] screen '{screen.id}' ({cfg.width_m} x {cfg.height_m} m, {cfg.px_w}x{cfg.px_h}px) + marker '{marker.id}' ({marker.type})")

    def set_camera(self, info: dict) -> None:
        """Phone told us which camera it streams -> switch to that camera's calibration profile."""
        zoom = float(info.get("zoom") or 1.0)
        key = camera_key(info.get("name", ""), zoom)
        self.camera, self.camera_key = info, key
        self.profile = self.profiles.load(key) if self.profiles else None
        self.profile_version += 1
        yaw = (self.profile or {}).get("yaw_offset_deg")
        if self.engine is not None:
            self.engine.set_yaw_offset_deg(yaw)
        print(
            f"[camera] {info.get('name')!r} zoom {zoom:g} {info.get('w')}x{info.get('h')} -> profile '{key}': "
            + (f"yaw offset {yaw:.1f} deg loaded" if yaw is not None else "not calibrated yet (press c / Calibrate)")
        )

    def save_yaw(self, yaw_deg: float) -> None:
        """Called by AimEngine after a calibration: store it in the ACTIVE camera's profile."""
        if self.profiles is None or self.camera_key is None:
            print("[camera] calibrated, but no camera has announced itself yet - not saved to a profile")
            return
        info = self.camera or {}
        self.profile = self.profiles.update(
            self.camera_key,
            name=info.get("name"),
            zoom=info.get("zoom"),
            width=info.get("w"),
            height=info.get("h"),
            yaw_offset_deg=yaw_deg,
        )
        self.profile_version += 1
        print(f"[camera] saved calibration to profile '{self.camera_key}'")

    def put_frame(self, f: RawFrame) -> None:
        with self._frame_lock:
            if self._latest_frame is not None:
                self.frames_overwritten += 1
            self._latest_frame = f
            self.frames_received += 1
        self.frame_event.set()
        cal = self.calibrator
        if cal is not None and cal.wants_frames:
            cal.offer(f)

    def take_frame(self) -> Optional[RawFrame]:
        with self._frame_lock:
            f, self._latest_frame = self._latest_frame, None
        self.frame_event.clear()
        return f


# --------------------------------------------------------------------------- vision (placeholder)
@dataclass
class VisionResult:
    annotated: np.ndarray
    phone_position: Optional[np.ndarray] = None  # (x, y, z) in the H-frame, metres; None = unknown
    info: str = ""


class VisionTracker:
    """TODO: your computer-vision part lives here.

    Planned algorithm (floor marker of known size at a known place):
      1. detect the marker (ArUco) / chessboard corners in the frame
      2. cv2.solvePnP(marker_corners_3d, corners_2d, K, dist) -> pose of marker in the CAMERA frame
      3. invert it -> camera pose in the MARKER frame, then apply marker->H-frame (your measurement)
      4. add the camera->phone-centre lever arm if you care about centimetres
    The orientation you pass in (`q_at_capture`) is the phone's orientation at the exact capture
    instant. You can use it to constrain/validate the PnP result (e.g. gravity direction tells you
    camera pitch/roll, which makes the position estimate much more stable).

    You need camera intrinsics K and distortion: calibrate once with a chessboard on the phone camera
    at the SAME resolution that you stream, and fill CAMERA_MATRIX below.
    """

    # Filled in by configure() from server/configs/markers/<id>.json (+ screens/<id>.json for the position)
    MARKER_TYPE = "aruco"  # "aruco" | "chessboard"
    MARKER_DICT = "DICT_4X4_50"
    MARKER_ID = 0
    MARKER_SIZE_M = 0.20  # aruco: side of the black square
    CHESS_CORNERS = (9, 6)  # chessboard: inner corners (cols, rows)
    CHESS_SQUARE_M = 0.025
    MARKER_ROTATION_DEG = 0.0
    # Marker centre in the H-frame (x right, y into screen, z up), metres.
    MARKER_POSITION_H = np.array([0.0, -2.0, -0.9])
    CAMERA_MATRIX: Optional[np.ndarray] = None  # TODO: 3x3 intrinsics
    DIST_COEFFS: Optional[np.ndarray] = None  # TODO

    def __init__(self) -> None:
        self._detector = None
        self._dict = None
        self._build_aruco()

    def configure(self, marker: MarkerSpec, position_h: tuple[float, float, float]) -> None:
        """Switch to another marker (called from the GUI thread when the phone picks a different config)."""
        self.MARKER_TYPE = marker.type
        self.MARKER_POSITION_H = np.array(position_h, dtype=float)
        self.MARKER_ROTATION_DEG = marker.rotation_deg
        if marker.type == "aruco":
            self.MARKER_DICT, self.MARKER_ID, self.MARKER_SIZE_M = marker.dictionary, marker.marker_id, marker.marker_size_m
            self._build_aruco()
        else:
            self.CHESS_CORNERS, self.CHESS_SQUARE_M = marker.inner_corners, marker.square_size_m

    def _build_aruco(self) -> None:
        self._detector = self._dict = None
        try:
            aruco = cv2.aruco
            self._dict = aruco.getPredefinedDictionary(getattr(aruco, self.MARKER_DICT))
            if hasattr(aruco, "ArucoDetector"):  # OpenCV >= 4.7
                self._detector = aruco.ArucoDetector(self._dict, aruco.DetectorParameters())
        except Exception as e:  # opencv without aruco module / unknown dictionary name
            print(f"[vision] ArUco unavailable for {self.MARKER_DICT}: {e}")

    def process(self, frame_bgr: np.ndarray, q_at_capture: Optional[np.ndarray]) -> VisionResult:
        vis = frame_bgr.copy()
        info = "no marker"
        if self.MARKER_TYPE == "chessboard":
            try:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
                found, pts = cv2.findChessboardCorners(gray, self.CHESS_CORNERS, flags)
                if found:
                    pts = cv2.cornerSubPix(
                        gray, pts, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                    )
                    cv2.drawChessboardCorners(vis, self.CHESS_CORNERS, pts, found)
                    info = f"chessboard {self.CHESS_CORNERS[0]}x{self.CHESS_CORNERS[1]} found"
                else:
                    info = f"chessboard {self.CHESS_CORNERS[0]}x{self.CHESS_CORNERS[1]}: not found"
            except Exception as e:
                info = f"chessboard error: {e}"
        elif self._dict is not None:
            try:
                if self._detector is not None:
                    corners, ids, _ = self._detector.detectMarkers(frame_bgr)
                else:
                    corners, ids, _ = cv2.aruco.detectMarkers(frame_bgr, self._dict)
                if ids is not None and len(ids):
                    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                    seen = [int(i[0]) for i in ids]
                    info = f"markers: {', '.join(map(str, seen))}" + ("" if self.MARKER_ID in seen else f" (want id {self.MARKER_ID})")
            except Exception as e:
                info = f"aruco error: {e}"

        # TODO: solvePnP -> camera position in the H-frame (use self.MARKER_* / CHESS_* for the 3D points and
        #       self.MARKER_POSITION_H / MARKER_ROTATION_DEG to go marker frame -> H-frame). Until then we return
        #       None and the AimEngine falls back to a fixed, hand-measured standing position.
        phone_position = None
        return VisionResult(annotated=vis, phone_position=phone_position, info=info)


# --------------------------------------------------------------------------- aiming geometry
@dataclass
class ScreenConfig:
    width_m: float = 0.70  # physical width of the screen's active area
    height_m: float = 0.40
    px_w: int = 1920
    px_h: int = 1080
    origin_px: tuple[int, int] = (0, 0)  # top-left of this display in the OS desktop (multi-monitor setups)
    name: str = ""


@dataclass
class AimState:
    t: float = 0.0
    hit_m: Optional[tuple[float, float]] = None  # (x right, z up) on the screen plane, metres
    hit_px: Optional[tuple[float, float]] = None
    on_screen: bool = False
    phone_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    position_is_default: bool = True


class AimEngine:
    """Combines the (fast) orientation stream with the (slow) position estimate."""

    def __init__(self, screen: ScreenConfig, default_position=(0.0, -2.0, -0.2), smoothing: float = 0.35):
        self.screen = screen
        self._lock = threading.Lock()
        self._default_pos = np.array(default_position, dtype=float)
        self._pos: Optional[np.ndarray] = None
        self._pos_time = 0.0
        self.yaw_offset = 0.0  # rad, rotates ENU heading into the screen frame
        self._smooth = smoothing  # EMA factor on screen pixels (1 = no smoothing)
        self._filtered: Optional[np.ndarray] = None
        self._latest_q: Optional[np.ndarray] = None
        self.state = AimState(phone_position=self._default_pos.copy())
        self.mouse: "MouseDriver | None" = None
        self.on_calibrated: Optional[Callable[[float], None]] = None  # called with yaw offset (deg) after calibrate()

    # ---- setup
    def set_screen(self, screen: ScreenConfig, default_position) -> None:
        """Switch to another physical screen. The vision position belonged to the old marker/screen -> dropped."""
        with self._lock:
            self.screen = screen
            self._default_pos = np.array(default_position, dtype=float)
            self._pos = None
            self._filtered = None

    # ---- inputs
    def set_phone_position(self, pos: np.ndarray) -> None:
        """Called by the vision thread whenever a new position estimate is available."""
        with self._lock:
            if self._pos is None:
                self._pos = np.asarray(pos, dtype=float)
            else:  # light low-pass: position changes slowly, vision is noisy
                self._pos = 0.7 * self._pos + 0.3 * np.asarray(pos, dtype=float)
            self._pos_time = time.time()

    def on_orientation(self, q: np.ndarray) -> None:
        """Called from the network thread for EVERY orientation sample (60+ Hz)."""
        with self._lock:
            self._latest_q = q
            pos = self._current_position()
            hit = self._ray_to_screen(q, pos)
            st = AimState(t=time.time(), phone_position=pos.copy(), position_is_default=self._pos is None)
            if hit is not None:
                st.hit_m = hit
                px = self._to_pixels(hit)
                if self._filtered is None:
                    self._filtered = np.array(px)
                else:
                    self._filtered += self._smooth * (np.array(px) - self._filtered)
                st.hit_px = (float(self._filtered[0]), float(self._filtered[1]))
                st.on_screen = 0 <= px[0] <= self.screen.px_w and 0 <= px[1] <= self.screen.px_h
            self.state = st
        if self.mouse is not None and st.hit_px is not None:
            self.mouse.set_target(*st.hit_px)

    def calibrate(self) -> None:
        """User points the phone at the exact screen centre and presses calibrate: that fixes the
        unknown angle between 'magnetic/arbitrary north' and the screen's normal."""
        with self._lock:
            if self._latest_q is None:
                return
            pos = self._current_position()
            d = quat_to_matrix(self._latest_q) @ AIM_AXIS
            want = np.arctan2(-pos[1], -pos[0])  # heading (atan2(y,x)) from phone to screen centre
            have = np.arctan2(d[1], d[0])
            self.yaw_offset = float(want - have)
            self._filtered = None
        deg = float(np.degrees(self.yaw_offset))
        print(f"[aim] calibrated, yaw offset = {deg:.1f} deg")
        if self.on_calibrated is not None:
            self.on_calibrated(deg)

    def set_yaw_offset_deg(self, deg: Optional[float]) -> None:
        """Load a stored calibration (None = this camera was never calibrated -> reset to 0)."""
        with self._lock:
            self.yaw_offset = float(np.radians(deg)) if deg is not None else 0.0
            self._filtered = None

    # ---- maths
    def _current_position(self) -> np.ndarray:
        # TODO: expire stale vision positions (e.g. marker lost for > 1 s) if you want
        return self._pos if self._pos is not None else self._default_pos

    def _ray_to_screen(self, q: np.ndarray, pos: np.ndarray) -> Optional[tuple[float, float]]:
        d = quat_to_matrix(q) @ AIM_AXIS  # pointing direction in ENU
        c, s = np.cos(self.yaw_offset), np.sin(self.yaw_offset)
        d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])  # ENU -> H-frame
        if d[1] <= 1e-3:  # pointing away from / parallel to the screen
            return None
        t = -pos[1] / d[1]
        hit = pos + t * d
        return float(hit[0]), float(hit[2])

    def _to_pixels(self, hit_m: tuple[float, float]) -> tuple[float, float]:
        x, z = hit_m
        return (
            (x / self.screen.width_m + 0.5) * self.screen.px_w,
            (0.5 - z / self.screen.height_m) * self.screen.px_h,
        )


# --------------------------------------------------------------------------- mouse
class MouseDriver(threading.Thread):
    """Moves the real cursor at a fixed rate from the latest target (decoupled from network)."""

    def __init__(self, px_w: int, px_h: int, rate_hz: float = 120.0, enabled: bool = False):
        super().__init__(daemon=True)
        self.enabled = enabled
        self._target: Optional[tuple[float, float]] = None
        self._period = 1.0 / rate_hz
        self._size = (px_w, px_h)
        self._origin = (0, 0)
        self._pg = None
        self._down = False
        try:
            import pyautogui

            pyautogui.PAUSE = 0
            pyautogui.FAILSAFE = False  # we have our own on/off key ('m')
            self._pg = pyautogui
        except Exception as e:
            print(f"[mouse] pyautogui unavailable ({e}); mouse control disabled")

    def set_geometry(self, px_w: int, px_h: int, origin: tuple[int, int] = (0, 0)) -> None:
        """Size of the target display and where its top-left corner sits in the OS desktop."""
        self._size = (px_w, px_h)
        self._origin = origin

    def set_target(self, x: float, y: float) -> None:
        self._target = (x, y)

    def button(self, down: bool) -> None:
        if not (self.enabled and self._pg):
            return
        if down and not self._down:
            self._pg.mouseDown()
        elif not down and self._down:
            self._pg.mouseUp()
        self._down = down

    def run(self) -> None:
        last = None
        while True:
            time.sleep(self._period)
            tgt = self._target
            if not (self.enabled and self._pg and tgt):
                continue
            x = int(min(max(tgt[0], 0), self._size[0] - 1)) + self._origin[0]
            y = int(min(max(tgt[1], 0), self._size[1] - 1)) + self._origin[1]
            if (x, y) != last:
                try:
                    self._pg.moveTo(x, y, _pause=False)
                except Exception:
                    pass
                last = (x, y)
