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
screen is vertical and treat ENU as H-frame rotated about Z by `yaw_offset`. `yaw_offset` is measured by VISION
(the marker pose gives the camera's heading in the H-frame; compared with the IMU it gives the offset) every time the
marker is seen - no manual calibration needed. The "re-centre" button is only an optional hand trim on top.
The phone points along its own +Y axis (the TOP EDGE, like a remote / laser pointer), so the back camera
(-Z) looks DOWN at the floor while aiming.

>>> Places you will want to edit are marked with  TODO.
"""
from __future__ import annotations

import math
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


# --------------------------------------------------------------------------- small math helpers
def rot_z(rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# OpenCV camera frame (x right, y down, z forward)  ->  W3C device frame (x right, y up the screen, z out of the screen).
# Valid for the back camera of a phone held in its natural PORTRAIT orientation (the browser delivers upright frames):
#     image right = device +X,   image down = device -Y,   camera forward = device -Z.
# The matrix is its own inverse, so the same matrix maps device -> camera.
CAM_FROM_DEVICE = np.diag([1.0, -1.0, -1.0])


# --------------------------------------------------------------------------- vision (solvePnP)
@dataclass
class VisionResult:
    annotated: np.ndarray
    phone_position: Optional[np.ndarray] = None  # (x, y, z) in the H-frame, metres; None = unknown
    info: str = ""
    distance_screen_m: Optional[float] = None  # perpendicular distance phone -> screen plane (= -y)
    distance_marker_m: Optional[float] = None  # straight-line distance camera -> marker centre
    reproj_px: Optional[float] = None  # RMS reprojection error of the accepted pose
    # Vision-derived heading calibration (None without an orientation sample / landscape stream):
    # rotation about Z that turns the sensor's ENU frame into the H-frame, i.e. what calibrate() estimates by hand.
    yaw_offset_rad: Optional[float] = None
    tilt_residual_deg: Optional[float] = None  # disagreement between "gravity from the IMU" and "up from the marker"


class VisionTracker:
    """Finds WHERE the phone is (and therefore how far it is from the screen) from a marker of known size on the floor.

    Algorithm (floor marker of known size at a known place):
      1. detect the marker (ArUco) / chessboard corners in the frame           -> 2D points
      2. cv2.solvePnP (IPPE for planar targets, 2 candidate poses)             -> marker pose in the CAMERA frame
         * the 2 IPPE solutions are told apart by reprojection error AND by the phone's gravity direction
           (`q_at_capture`, the IMU orientation at the exact capture instant)
         * a chessboard whose pattern is symmetric (7x7 corners looks the same turned by 90 deg) yields several
           equally good labellings - the one closest to the last / expected standing position wins
      3. invert it                                                              -> camera pose in the MARKER frame
      4. marker frame -> H-frame with MARKER_POSITION_H / MARKER_ROTATION_DEG   -> phone position in the H-frame
      5. sanity gates: size, reprojection error, "teleport" rejection (needs a few consecutive frames to jump)

    Marker frame: origin = marker centre, x = marker right, y = marker "up", z = out of the marker face. With
    rotation_deg = 0 and the marker lying face-up on the floor this equals the H-frame (x right, y into the screen, z up);
    rotation_deg turns it counter-clockwise (seen from above) around Z.

    As a by-product the full camera ORIENTATION in the H-frame is known. Compared with the IMU quaternion it yields the
    heading offset between the sensor's world (ENU) and the screen (`yaw_offset_rad`) - the same number the manual
    "point at the centre and press calibrate" step estimates. Enable it with `main.py --auto-yaw`.

    Camera intrinsics K / distortion come from the per-camera profile (phone app: "Calibrate camera"). Without them a
    guessed pinhole model (f ~ 0.8 * long image side) is used so the demo works out of the box; distances then carry
    a scale error of roughly +-15 %, and the overlay says "K guessed".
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
    CAMERA_MATRIX: Optional[np.ndarray] = None  # 3x3 intrinsics (set by main.py from the camera profile)
    DIST_COEFFS: Optional[np.ndarray] = None

    # ---- tuning
    GUESS_FOCAL_FACTOR = 0.8  # f ~ factor * long side, only used when no calibration exists
    MIN_MARKER_PX = 18.0  # sqrt(area) of the marker in the image below which the pose is too noisy to use
    MAX_REPROJ_BASE_PX = 2.0  # reprojection gate = base + per_px * long image side
    MAX_REPROJ_PER_PX = 0.003
    # Picking between the two IPPE solutions: the wrong one of a pair usually differs from "gravity" by 20-60 deg while the
    # IMU is good to 1-3 deg, so gravity must clearly beat a ~1 px reprojection difference (was 0.2 px/deg = too weak).
    GRAVITY_WEIGHT_PX_PER_DEG = 1.0  # score = reproj_px + weight * (gravity disagreement in degrees)
    MAX_TILT_DEG = 20.0  # a pose whose "up" disagrees with the IMU's gravity by more than this is garbage -> frame dropped
    # "Teleport" gate. A step is plausible if it is shorter than BASE + SPEED * (time since the last accepted fix).
    JUMP_BASE_M = 0.35
    JUMP_SPEED_MPS = 2.5
    JUMP_ACCEPT_AFTER = 5  # an implausible position is only believed after this many frames ...
    JUMP_CONFIRM_RADIUS_M = 0.25  # ... that all agree with EACH OTHER (before: any 5 rejections in a row counted)
    JUMP_CONFIRM_WINDOW_S = 1.5
    MEMORY_S = 5.0  # how long the last position is used as reference
    # Labelling choice for symmetric boards (see _pick_labelling)
    HEADING_MIN_HORIZ = 0.35  # |horizontal part of the phone's top-edge vector| needed to use the aim-at-screen prior

    def __init__(self) -> None:
        self._detector = None
        self._dict = None
        self._build_aruco()
        self.prior_position_h = np.array([0.0, -2.0, -0.2])  # expected standing position (set by main.py)
        self._last_pos: Optional[np.ndarray] = None
        self._last_t = 0.0
        self._pend_pos: Optional[np.ndarray] = None  # candidate for a confirmed jump
        self._pend_n = 0
        self._pend_t = 0.0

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
        self._last_pos, self._pend_pos, self._pend_n = None, None, 0  # the old position belonged to the old marker

    def _build_aruco(self) -> None:
        self._detector = self._dict = None
        try:
            aruco = cv2.aruco
            self._dict = aruco.getPredefinedDictionary(getattr(aruco, self.MARKER_DICT))
            if hasattr(aruco, "ArucoDetector"):  # OpenCV >= 4.7
                params = aruco.DetectorParameters()
                params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX  # sub-pixel corners = cm-level distance
                self._detector = aruco.ArucoDetector(self._dict, params)
        except Exception as e:  # opencv without aruco module / unknown dictionary name
            print(f"[vision] ArUco unavailable for {self.MARKER_DICT}: {e}")

    # ------------------------------------------------------------------ main entry
    def process(
        self,
        frame_bgr: np.ndarray,
        q_at_capture: Optional[np.ndarray] = None,
        screen_angle: int = 0,
        yaw_ref: Optional[float] = None,
    ) -> VisionResult:
        """`yaw_ref` = the engine's current ENU->H heading offset (rad) if it is trustworthy, else None. It is only used
        to tell apart the equally good labellings of a symmetric chessboard."""
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        img_pts, info = self._detect(frame_bgr, vis)
        res = VisionResult(annotated=vis, info=info)
        if img_pts is None:
            return res
        K, D, guessed = self._intrinsics(w, h)
        try:
            self._estimate(img_pts, K, D, q_at_capture, screen_angle, res, vis, yaw_ref)
        except cv2.error as e:
            res.info = f"{info} | pose error: {e}"
            return res
        if guessed and res.phone_position is not None:
            res.info += " [K guessed - calibrate the camera]"
        return res

    # ------------------------------------------------------------------ 1. detection
    def _detect(self, frame_bgr: np.ndarray, vis: np.ndarray) -> tuple[Optional[np.ndarray], str]:
        """-> (2D image points in the order of _object_variants(), status text). None = marker not usable."""
        if self.MARKER_TYPE == "chessboard":
            try:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                name = f"chessboard {self.CHESS_CORNERS[0]}x{self.CHESS_CORNERS[1]}"
                # the sector-based detector copes much better with oblique / small boards and is sub-pixel accurate
                found, pts = False, None
                try:
                    found, pts = cv2.findChessboardCornersSB(
                        gray, self.CHESS_CORNERS, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
                    )
                except (cv2.error, AttributeError):
                    pass
                if not found:
                    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
                    found, pts = cv2.findChessboardCorners(gray, self.CHESS_CORNERS, flags)
                    if found:
                        pts = cv2.cornerSubPix(
                            gray, pts, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                        )
                if not found:
                    return None, f"{name}: not found"
                cv2.drawChessboardCorners(vis, self.CHESS_CORNERS, pts, found)
                return pts.reshape(-1, 2).astype(np.float64), f"{name} found"
            except Exception as e:
                return None, f"chessboard error: {e}"
        if self._dict is None:
            return None, "no marker (ArUco unavailable)"
        try:
            if self._detector is not None:
                corners, ids, _ = self._detector.detectMarkers(frame_bgr)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(frame_bgr, self._dict)
        except Exception as e:
            return None, f"aruco error: {e}"
        if ids is None or not len(ids):
            return None, "no marker"
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        seen = [int(i) for i in np.asarray(ids).reshape(-1)]  # (N,1) in OpenCV 4, (N,) in OpenCV 5
        if self.MARKER_ID not in seen:
            return None, f"markers: {', '.join(map(str, seen))} (want id {self.MARKER_ID})"
        pts = np.asarray(corners[seen.index(self.MARKER_ID)]).reshape(4, 2).astype(np.float64)  # TL, TR, BR, BL
        return pts, f"marker id {self.MARKER_ID}"

    def _object_variants(self) -> list[np.ndarray]:
        """3D points (marker frame, z = 0) matching the detected 2D points. One entry per possible labelling."""
        if self.MARKER_TYPE != "chessboard":
            s = self.MARKER_SIZE_M / 2.0  # TL, TR, BR, BL - the order IPPE_SQUARE and the ArUco detector both use
            return [np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]])]
        cols, rows = self.CHESS_CORNERS
        sq = self.CHESS_SQUARE_M
        xs = (np.arange(cols) - (cols - 1) / 2.0) * sq
        ys = ((rows - 1) / 2.0 - np.arange(rows)) * sq  # detector row 0 is the top row -> +y
        gx, gy = np.meshgrid(xs, ys)
        base = np.stack([gx.ravel(), gy.ravel(), np.zeros(cols * rows)], axis=1)
        # OpenCV may start counting at any corner that looks the same: turned by 180 deg (any board) or by
        # 90/270 deg as well (square grid). We solve every labelling and keep the one nearest the expected position.
        ks = (0, 1, 2, 3) if cols == rows else (0, 2)
        return [base @ rot_z(k * np.pi / 2.0).T for k in ks]

    # ------------------------------------------------------------------ 2.-5. pose
    def _intrinsics(self, w: int, h: int) -> tuple[np.ndarray, Optional[np.ndarray], bool]:
        K, D = self.CAMERA_MATRIX, self.DIST_COEFFS
        if K is not None:
            return np.asarray(K, dtype=np.float64), (None if D is None else np.asarray(D, dtype=np.float64)), False
        f = self.GUESS_FOCAL_FACTOR * max(w, h)
        return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]]), None, True

    def _solve(self, obj: np.ndarray, img: np.ndarray, K: np.ndarray, D: Optional[np.ndarray]) -> list:
        """All candidate (rvec, tvec) for one labelling. IPPE returns both solutions of the planar ambiguity."""
        sols: list = []
        flags = cv2.SOLVEPNP_IPPE_SQUARE if self.MARKER_TYPE != "chessboard" else cv2.SOLVEPNP_IPPE
        try:
            out = cv2.solvePnPGeneric(obj, img, K, D, flags=flags)
            sols = list(zip(out[1], out[2]))
        except cv2.error:
            pass
        if not sols:
            ok, rv, tv = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                sols.append((rv, tv))
        return sols

    def _evaluate(self, obj, img, rv, tv, K, D, R_d2e: Optional[np.ndarray], last_pos: Optional[np.ndarray] = None) -> Optional[dict]:
        """Camera pose in the H-frame for one candidate + its quality; None if physically impossible."""
        rv = np.asarray(rv, dtype=np.float64).reshape(3, 1)
        tv = np.asarray(tv, dtype=np.float64).reshape(3, 1)
        R_cm, _ = cv2.Rodrigues(rv)  # marker -> camera
        cam_m = -R_cm.T @ tv.reshape(3)  # camera centre in the marker frame
        if tv[2, 0] <= 0 or cam_m[2] <= 0:  # marker behind the camera / camera below the marker plane
            return None
        proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        R_mh = rot_z(np.radians(self.MARKER_ROTATION_DEG))  # marker -> H
        R_ch = R_mh @ R_cm.T  # camera -> H
        R_dh = R_ch @ CAM_FROM_DEVICE  # device -> H as seen by VISION
        pos = R_mh @ cam_m + self.MARKER_POSITION_H
        top = R_dh[:, 1]  # the phone's top edge (the aiming axis) in the H-frame
        tilt = 0.0
        yaw = None
        if R_d2e is not None:
            # gravity: the "up" the marker sees, written in device coordinates, must equal the IMU's "up"
            tilt = float(np.degrees(np.arccos(np.clip(float(np.dot(R_dh[2], R_d2e[2])), -1.0, 1.0))))
            # Heading offset Rz(yaw) with  Rz(yaw) * (device axes in ENU) ~= (device axes in H). Least-squares over all three
            # device axes (closed form): far less sensitive to a small tilt error than reading one matrix element, because
            # an axis that is nearly vertical simply contributes (almost) nothing.
            a, b = R_d2e, R_dh
            yaw = float(np.arctan2(np.sum(a[0] * b[1] - a[1] * b[0]), np.sum(a[0] * b[0] + a[1] * b[1])))
        score = err
        if R_d2e is not None:
            score += self.GRAVITY_WEIGHT_PX_PER_DEG * tilt
        elif last_pos is not None:  # no IMU: prefer the solution that continues the track
            score += 3.0 * float(np.linalg.norm(pos - last_pos))
        return {
            "obj": obj,
            "rv": rv,
            "tv": tv,
            "err": err,
            "pos": pos,
            "tilt": tilt,
            "yaw": yaw,
            "top": top,
            "score": score,
        }

    @staticmethod
    def _wrap(a: float) -> float:
        return float(np.arctan2(np.sin(a), np.cos(a)))

    def _pick_labelling(self, cands: list[dict], yaw_ref: Optional[float], now: float) -> tuple[dict, str]:
        """A symmetric chessboard (7x7 corners looks identical turned by 90 deg, any board by 180 deg) gives several equally
        good poses that differ only by a rotation about the marker centre. The old rule 'nearest to the last/default
        position' is a coin flip whenever the user stands within ~1 m of the board (the candidates are then closer to
        each other than to the default position) and, once wrong, stays wrong. What really tells them apart is the
        HEADING, because every wrong labelling turns the phone's heading by 90 / 180 deg:

          1. yaw_ref known (the engine already locked the ENU->H heading, kept alive by the IMU): the labelling whose
             implied heading offset matches it wins - this is continuity, it survives walking around and fast turns.
          2. otherwise: the user is aiming at the screen, so the phone's top edge must point from where it stands
             towards the screen centre. That is true to well within +-45 deg in practice, which is all that is needed.
          3. last resort: nearest to the last position / the expected standing position.
        """
        if len(cands) == 1:
            return cands[0], "single"
        if yaw_ref is not None and all(c["yaw"] is not None for c in cands):
            return min(cands, key=lambda c: abs(self._wrap(c["yaw"] - yaw_ref))), "imu-heading"
        if all(float(np.hypot(c["top"][0], c["top"][1])) > self.HEADING_MIN_HORIZ for c in cands):
            def aim_err(c: dict) -> float:
                heading = np.arctan2(c["top"][1], c["top"][0])
                to_screen = np.arctan2(-c["pos"][1], -c["pos"][0])
                return abs(self._wrap(heading - to_screen))

            return min(cands, key=aim_err), "aim-prior"
        ref = self._last_pos if (self._last_pos is not None and now - self._last_t < self.MEMORY_S) else self.prior_position_h
        return min(cands, key=lambda c: float(np.linalg.norm(c["pos"] - ref))), "position"

    def _estimate(self, img, K, D, q_at_capture, screen_angle, res: VisionResult, vis: np.ndarray, yaw_ref: Optional[float] = None) -> None:
        now = time.time()
        h, w = vis.shape[:2]
        # Gravity / heading checks need to know how the camera sits in the phone: only known for the upright portrait stream.
        R_d2e = quat_to_matrix(q_at_capture) if (q_at_capture is not None and int(screen_angle) % 360 == 0) else None
        recent = self._last_pos if (self._last_pos is not None and now - self._last_t < self.MEMORY_S) else None

        per_labelling = []
        for obj in self._object_variants():
            cands = [self._evaluate(obj, img, rv, tv, K, D, R_d2e, recent) for rv, tv in self._solve(obj, img, K, D)]
            cands = [c for c in cands if c is not None]
            if cands:
                per_labelling.append(min(cands, key=lambda c: c["score"]))
        if not per_labelling:
            res.info += " | no valid pose"
            return
        best, how = self._pick_labelling(per_labelling, yaw_ref, now)

        # polish with Levenberg-Marquardt, keep it only if it really is better
        try:
            rv2, tv2 = cv2.solvePnPRefineLM(best["obj"], img, K, D, best["rv"].copy(), best["tv"].copy())
            ref_c = self._evaluate(best["obj"], img, rv2, tv2, K, D, R_d2e, recent)
            if ref_c is not None and ref_c["err"] <= best["err"]:
                best = ref_c
        except cv2.error:
            pass

        # ---- gates
        size_px = float(np.sqrt(cv2.contourArea(cv2.convexHull(img.astype(np.float32)))))
        max_err = self.MAX_REPROJ_BASE_PX + self.MAX_REPROJ_PER_PX * max(w, h)
        if size_px < self.MIN_MARKER_PX:
            res.info += f" | too small ({size_px:.0f}px) - move closer / use a bigger marker"
            return
        if best["err"] > max_err:
            res.info += f" | rejected: reprojection {best['err']:.1f}px > {max_err:.1f}px"
            return
        if R_d2e is not None and best["tilt"] > self.MAX_TILT_DEG:
            # pose and IMU disagree about which way is up: planar-pose flip, or the IMU sample is not from this frame
            res.info += f" | rejected: marker 'up' disagrees with IMU gravity by {best['tilt']:.0f} deg"
            return
        pos = best["pos"]
        if recent is not None:
            step = float(np.linalg.norm(pos - recent))
            allowed = self.JUMP_BASE_M + self.JUMP_SPEED_MPS * (now - self._last_t)
            if step > allowed:
                # believe a big jump only when several frames in a row agree with EACH OTHER
                if self._pend_pos is not None and now - self._pend_t < self.JUMP_CONFIRM_WINDOW_S and float(
                    np.linalg.norm(pos - self._pend_pos)
                ) < self.JUMP_CONFIRM_RADIUS_M:
                    self._pend_n += 1
                else:
                    self._pend_n = 1
                self._pend_pos, self._pend_t = pos.copy(), now
                if self._pend_n < self.JUMP_ACCEPT_AFTER:
                    res.info += f" | jump {step:.2f} m ignored ({self._pend_n}/{self.JUMP_ACCEPT_AFTER})"
                    return
        self._pend_pos, self._pend_n = None, 0
        self._last_pos, self._last_t = pos.copy(), now

        # ---- result
        res.phone_position = pos
        res.distance_screen_m = float(-pos[1])
        res.distance_marker_m = float(np.linalg.norm(pos - self.MARKER_POSITION_H))
        res.reproj_px = best["err"]
        if best["yaw"] is not None:
            res.yaw_offset_rad, res.tilt_residual_deg = best["yaw"], best["tilt"]
        try:
            cv2.drawFrameAxes(vis, K, D, best["rv"], best["tv"], float(np.max(np.ptp(best["obj"], axis=0))) * 0.6)
        except Exception:
            pass
        res.info += (
            f" | pos {pos[0]:+.2f} {pos[1]:+.2f} {pos[2]:+.2f} m | screen {res.distance_screen_m:.2f} m"
            f" | err {best['err']:.1f}px"
        )
        if best["yaw"] is not None:
            res.info += f" | tilt {best['tilt']:.0f}deg"
        if how not in ("single",):
            res.info += f" | label:{how}"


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
    position_age_s: Optional[float] = None  # seconds since the last vision fix (None = never / fallback position)
    distance_screen_m: float = 0.0  # perpendicular distance phone -> screen plane
    distance_centre_m: float = 0.0  # straight-line distance phone -> screen centre
    yaw_offset_deg: float = 0.0
    yaw_age_s: Optional[float] = None  # seconds since the heading was last confirmed by the marker / a manual calibrate
    trim_deg: tuple[float, float] = (0.0, 0.0)  # (yaw, pitch) hand-trim from the optional re-centre


class OneEuroFilter:
    """1-euro filter (Casiez et al.): heavy smoothing while the hand is still (no jitter), almost none while it moves
    fast (no lag). `min_cutoff` (Hz) sets the jitter suppression at rest, `beta` how fast the cutoff opens with speed."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._t: Optional[float] = None
        self._x: Optional[np.ndarray] = None
        self._dx = np.zeros(2)
        self._xf: Optional[np.ndarray] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._t is None or self._x is None or self._xf is None:
            self._t, self._x, self._xf = t, x.copy(), x.copy()
            return x
        dt = min(max(t - self._t, 1e-3), 0.1)
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._xf = a * x + (1.0 - a) * self._xf
        self._t, self._x = t, x.copy()
        return self._xf.copy()


class AimEngine:
    """Combines the (fast) orientation stream with the (slow) position estimate.

    position (vision, ~10-30 Hz)  +  direction (IMU, 60+ Hz)  ->  ray  ->  intersection with the screen plane Y = 0
    -> metres on the screen -> pixels -> 1-euro filter -> mouse.
    """

    POSITION_JUMP_M = 0.5  # a vision fix further away than this from the filtered one = the user walked -> follow at once
    YAW_BLEND = 0.08  # weight of one vision heading sample once locked (1 deg of heading = ~12 cm on the screen at 2 m!)
    YAW_STALE_S = 30.0  # after this long without the marker the heading is no longer trusted as reference (IMU may have drifted)
    YAW_OUTLIER_RAD = np.radians(35.0)  # a sample this far from the locked heading must repeat before it is believed
    YAW_OUTLIER_CONFIRM = 8
    CALIBRATE_RELOCK_RAD = np.radians(30.0)  # re-centre error above this = the heading is wrong, not just the way you hold the phone

    def __init__(self, screen: ScreenConfig, default_position=(0.0, -2.0, -0.2), smoothing: float = 0.35):
        self.screen = screen
        self._lock = threading.Lock()
        self._default_pos = np.array(default_position, dtype=float)
        self._pos: Optional[np.ndarray] = None
        self._pos_time = 0.0
        self.yaw_offset = 0.0  # rad, rotates ENU heading into the screen frame
        self._yaw_ref_time = 0.0  # when yaw_offset was last confirmed by vision / a manual calibration (0 = never)
        self._yaw_pending: Optional[tuple[float, int]] = None
        self.trim_yaw = 0.0  # rad  - optional hand trim from calibrate() while the marker supplies the heading
        self.trim_pitch = 0.0  # rad
        # (aim point - camera) in DEVICE coordinates, metres. The camera sits a few cm away from the phone's top edge /
        # centre; once the phone is tilted that lever arm moves the ray origin. (0,0,0) = the ray starts at the camera.
        self.aim_origin_dev = np.zeros(3)
        self._smooth = smoothing  # 1 = no smoothing, smaller = steadier (and a little laggier)
        self._filter = self._make_filter()
        self._latest_q: Optional[np.ndarray] = None
        self.state = AimState(phone_position=self._default_pos.copy())
        self.mouse: "MouseDriver | None" = None
        self.on_calibrated: Optional[Callable[[float], None]] = None  # called with yaw offset (deg) after calibrate()

    def _make_filter(self) -> Optional[OneEuroFilter]:
        if self._smooth >= 1.0:
            return None
        # beta is expressed per pixel/second, so scale it with the screen resolution
        return OneEuroFilter(0.5 + 2.5 * self._smooth, 0.012 * 1920.0 / max(self.screen.px_w, 1))

    # ---- setup
    def set_screen(self, screen: ScreenConfig, default_position) -> None:
        """Switch to another physical screen. The vision position belonged to the old marker/screen -> dropped."""
        with self._lock:
            self.screen = screen
            self._default_pos = np.array(default_position, dtype=float)
            self._pos = None
            self._filter = self._make_filter()

    @property
    def default_position(self) -> np.ndarray:
        return self._default_pos.copy()

    # ---- inputs
    def set_phone_position(self, pos: np.ndarray) -> None:
        """Called by the vision thread whenever a new position estimate is available."""
        pos = np.asarray(pos, dtype=float)
        with self._lock:
            if self._pos is None or float(np.linalg.norm(pos - self._pos)) > self.POSITION_JUMP_M:
                self._pos = pos
            else:  # light low-pass: position changes slowly, vision is noisy
                self._pos = 0.7 * self._pos + 0.3 * pos
            self._pos_time = time.time()

    @staticmethod
    def _wrap(a: float) -> float:
        return float(np.arctan2(np.sin(a), np.cos(a)))

    def yaw_reference(self) -> Optional[float]:
        """The current ENU->H heading offset if it was confirmed recently, else None. VisionTracker uses it to pick the
        right labelling of a symmetric chessboard."""
        with self._lock:
            if self._yaw_ref_time and time.time() - self._yaw_ref_time < self.YAW_STALE_S:
                return self.yaw_offset
        return None

    def set_vision_yaw(self, yaw_rad: float, weight: Optional[float] = None, tilt_deg: float = 0.0) -> None:
        """Heading offset measured by vision (VisionResult.yaw_offset_rad): the marker is the compass, so no manual
        calibration is needed and a drifting / magnetically disturbed IMU heading is corrected whenever the marker is
        seen. The first sample (or the first after the marker was lost for YAW_STALE_S) snaps; later ones are blended on
        the circle, weighted down when the marker pose and gravity disagree (`tilt_deg`); a sample far from the locked
        heading is ignored until it repeats (so one bad frame cannot swing the aim)."""
        now = time.time()
        with self._lock:
            w = self.YAW_BLEND if weight is None else weight
            err = self._wrap(yaw_rad - self.yaw_offset)
            fresh = self._yaw_ref_time > 0 and now - self._yaw_ref_time < self.YAW_STALE_S
            snap = not fresh
            if fresh and abs(err) > self.YAW_OUTLIER_RAD:
                prev, n = self._yaw_pending if self._yaw_pending is not None else (yaw_rad, 0)
                n = n + 1 if abs(self._wrap(yaw_rad - prev)) < np.radians(8.0) else 1
                self._yaw_pending = (yaw_rad, n)
                if n < self.YAW_OUTLIER_CONFIRM:
                    return
                snap = True
            if snap:
                self.yaw_offset = float(yaw_rad)
                if self._filter is not None:
                    self._filter.reset()
            else:
                w *= float(np.clip(1.0 - tilt_deg / 12.0, 0.2, 1.0))
                self.yaw_offset = float(self.yaw_offset + w * err)
            self._yaw_pending = None
            self._yaw_ref_time = now

    def on_orientation(self, q: np.ndarray) -> None:
        """Called from the network thread for EVERY orientation sample (60+ Hz)."""
        now = time.time()
        with self._lock:
            self._latest_q = q
            pos = self._current_position()
            hit = self._ray_to_screen(q, pos)
            has_fix = self._pos is not None
            st = AimState(
                t=now,
                phone_position=pos.copy(),
                position_is_default=not has_fix,
                position_age_s=(now - self._pos_time) if has_fix else None,
                distance_screen_m=float(-pos[1]),
                distance_centre_m=float(np.linalg.norm(pos)),
                yaw_offset_deg=float(np.degrees(self.yaw_offset)),
                yaw_age_s=(now - self._yaw_ref_time) if self._yaw_ref_time else None,
                trim_deg=(float(np.degrees(self.trim_yaw)), float(np.degrees(self.trim_pitch))),
            )
            if hit is not None:
                st.hit_m = hit
                px = np.array(self._to_pixels(hit))
                filt = self._filter(px, now) if self._filter is not None else px
                st.hit_px = (float(filt[0]), float(filt[1]))
                st.on_screen = 0 <= px[0] <= self.screen.px_w and 0 <= px[1] <= self.screen.px_h
            self.state = st
        if self.mouse is not None and st.hit_px is not None:
            self.mouse.set_target(*st.hit_px)

    def calibrate(self) -> None:
        """OPTIONAL re-centre: point at the exact screen centre and press it.

        * Heading is normally supplied by the marker (set_vision_yaw), so a small error here is NOT a heading error - it is
          how you hold the phone / a small bias of the pointing axis. That is stored as a hand trim (yaw + pitch) on top
          of the vision heading, so the marker does not overwrite it a second later.
        * If the error is large (> 30 deg), or there is no fresh vision heading (marker never seen, or no camera), the
          heading itself is wrong: it is re-set as before (the old behaviour) and saved to the camera profile.
        """
        with self._lock:
            if self._latest_q is None:
                return
            pos = self._current_position()
            d = self._dir_h(self._latest_q)  # without trim
            want_az = float(np.arctan2(-pos[1], -pos[0]))  # heading from the phone to the screen centre
            to_c = -pos / max(float(np.linalg.norm(pos)), 1e-6)
            want_el = float(np.arcsin(np.clip(to_c[2], -1.0, 1.0)))
            have_az = float(np.arctan2(d[1], d[0]))
            have_el = float(np.arcsin(np.clip(d[2], -1.0, 1.0)))
            err_az = self._wrap(want_az - have_az)
            now = time.time()
            fresh = self._yaw_ref_time > 0 and now - self._yaw_ref_time < self.YAW_STALE_S
            relock = (not fresh) or abs(err_az) > self.CALIBRATE_RELOCK_RAD
            if relock:
                self.yaw_offset = self._wrap(self.yaw_offset + err_az)
                self.trim_yaw = 0.0
                self._yaw_ref_time, self._yaw_pending = now, None
            else:
                self.trim_yaw = err_az
            self.trim_pitch = want_el - have_el
            if self._filter is not None:
                self._filter.reset()
            yaw_deg = float(np.degrees(self.yaw_offset))
        if relock:
            print(f"[aim] heading set by calibration, yaw offset = {yaw_deg:.1f} deg")
            if self.on_calibrated is not None:
                self.on_calibrated(yaw_deg)
        else:
            print(f"[aim] re-centred: trim yaw {np.degrees(self.trim_yaw):+.1f} deg, pitch {np.degrees(self.trim_pitch):+.1f} deg (heading comes from the marker)")

    def clear_trim(self) -> None:
        with self._lock:
            self.trim_yaw = self.trim_pitch = 0.0

    def set_yaw_offset_deg(self, deg: Optional[float]) -> None:
        """Load a stored calibration as a STARTING GUESS (None = this camera was never calibrated -> 0). It is deliberately not
        marked as confirmed: the first marker sighting replaces it."""
        with self._lock:
            self.yaw_offset = float(np.radians(deg)) if deg is not None else 0.0
            self._yaw_ref_time = 0.0
            self._yaw_pending = None
            if self._filter is not None:
                self._filter.reset()

    # ---- maths
    def _current_position(self) -> np.ndarray:
        # The last vision fix stays valid while the marker is out of view (the user rarely walks while aiming);
        # AimState.position_age_s tells the GUI how old it is. A new screen/marker config drops it.
        return self._pos if self._pos is not None else self._default_pos

    def _rot_enu_to_h(self, v: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.yaw_offset), np.sin(self.yaw_offset)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

    def _dir_h(self, q: np.ndarray) -> np.ndarray:
        """Pointing direction (device +Y) in the H-frame, WITHOUT the hand trim."""
        return self._rot_enu_to_h(quat_to_matrix(q) @ AIM_AXIS)

    def _ray_to_screen(self, q: np.ndarray, pos: np.ndarray) -> Optional[tuple[float, float]]:
        d = self._dir_h(q)
        if self.trim_yaw or self.trim_pitch:  # optional re-centre trim, applied as azimuth / elevation offsets
            az = np.arctan2(d[1], d[0]) + self.trim_yaw
            el = np.arcsin(np.clip(d[2], -1.0, 1.0)) + self.trim_pitch
            d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        if d[1] <= 1e-3:  # pointing away from / parallel to the screen
            return None
        origin = pos
        if np.any(self.aim_origin_dev):  # ray starts at the aim point, not at the camera
            origin = pos + self._rot_enu_to_h(quat_to_matrix(q) @ self.aim_origin_dev)
        t = -origin[1] / d[1]
        hit = origin + t * d
        return float(hit[0]), float(hit[2])

    def _to_pixels(self, hit_m: tuple[float, float]) -> tuple[float, float]:
        x, z = hit_m
        return (
            (x / self.screen.width_m + 0.5) * self.screen.px_w,
            (0.5 - z / self.screen.height_m) * self.screen.px_h,
        )


# --------------------------------------------------------------------------- mouse
class MouseDriver(threading.Thread):
    """Moves the real cursor at a fixed rate from the latest target (decoupled from network).

    * the cursor is clamped to the target display, so aiming past the edge parks it on the edge
    * FIRE = left button down/up; the button is always released when control is switched off or the phone disconnects
    """

    def __init__(self, px_w: int, px_h: int, rate_hz: float = 120.0, enabled: bool = False):
        super().__init__(daemon=True)
        self._enabled = enabled
        self._target: Optional[tuple[float, float]] = None
        self._period = 1.0 / rate_hz
        self._size = (px_w, px_h)
        self._origin = (0, 0)
        self._pg = None
        self._buttons_down: set[str] = set()
        self._keys_down: set[str] = set()  # arrow keys currently held (touchpad -> keys)
        self._scroll_remainder = 0.0
        self._scroll_px_per_click = 0.24  # 100x faster than the original 24 px per click
        self._io_lock = threading.Lock()
        try:
            import pyautogui

            pyautogui.PAUSE = 0
            pyautogui.MINIMUM_DURATION = 0
            pyautogui.FAILSAFE = False  # we have our own on/off key ('m')
            self._pg = pyautogui
        except Exception as e:
            print(f"[mouse] pyautogui unavailable ({e}); mouse control disabled")

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)
        if not self._enabled:
            self.release()
            self.release_keys()
            with self._io_lock:
                self._scroll_remainder = 0.0

    def set_geometry(self, px_w: int, px_h: int, origin: tuple[int, int] = (0, 0)) -> None:
        """Size of the target display and where its top-left corner sits in the OS desktop."""
        self._size = (px_w, px_h)
        self._origin = origin

    def set_target(self, x: float, y: float) -> None:
        self._target = (x, y)

    def button(self, down: bool, button: str = "left") -> None:
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button}")
        if not down:
            with self._io_lock:
                if button in self._buttons_down:
                    try:
                        if self._pg:
                            if button == "left":
                                self._pg.mouseUp(_pause=False)
                            else:
                                self._pg.mouseUp(button=button, _pause=False)
                    except Exception:
                        pass
                    self._buttons_down.discard(button)
            return
        if not (self._enabled and self._pg):
            return
        with self._io_lock:
            if not (self._enabled and self._pg):
                return
            if button not in self._buttons_down:
                try:
                    if button == "left":
                        self._pg.mouseDown(_pause=False)
                    else:
                        self._pg.mouseDown(button=button, _pause=False)
                    self._buttons_down.add(button)
                except Exception:
                    pass

    def scroll(self, dy: float) -> None:
        if not math.isfinite(dy) or not (self._enabled and self._pg):
            return
        with self._io_lock:
            if not (self._enabled and self._pg):
                return
            self._scroll_remainder -= dy / self._scroll_px_per_click
            clicks = math.trunc(self._scroll_remainder)
            if clicks:
                self._scroll_remainder -= clicks
                try:
                    self._pg.scroll(clicks, _pause=False)
                except Exception:
                    pass

    def type_text(self, text: str) -> None:
        if not text or not (self._enabled and self._pg):
            return
        with self._io_lock:
            if not (self._enabled and self._pg):
                return
            try:
                self._pg.write(text, interval=0, _pause=False)
            except Exception as e:
                print(f"[mouse] text entry failed: {e}")

    def press_backspace(self, count: int) -> None:
        if count <= 0 or not (self._enabled and self._pg):
            return
        with self._io_lock:
            if not (self._enabled and self._pg):
                return
            try:
                self._pg.press("backspace", presses=count, interval=0, _pause=False)
            except Exception as e:
                print(f"[mouse] text editing failed: {e}")

    def set_keys(self, left: bool, right: bool, up: bool, down: bool) -> None:
        """Hold exactly these arrow keys (touchpad in mouse mode). Only acts while mouse control is on."""
        if not (self._enabled and self._pg):
            self.release_keys()
            return
        want = {n for n, on in (("left", left), ("right", right), ("up", up), ("down", down)) if on}
        with self._io_lock:
            for n in self._keys_down - want:
                try:
                    self._pg.keyUp(n, _pause=False)
                except Exception:
                    pass
            for n in want - self._keys_down:
                try:
                    self._pg.keyDown(n, _pause=False)
                except Exception:
                    pass
            self._keys_down = want

    def release_keys(self) -> None:
        """Let go of every arrow key we are holding (safe to call at any time)."""
        with self._io_lock:
            for n in self._keys_down:
                if self._pg:
                    try:
                        self._pg.keyUp(n, _pause=False)
                    except Exception:
                        pass
            self._keys_down = set()

    def release(self) -> None:
        """Let go of every mouse button that is held (safe to call at any time)."""
        with self._io_lock:
            for button in self._buttons_down:
                try:
                    if self._pg:
                        if button == "left":
                            self._pg.mouseUp(_pause=False)
                        else:
                            self._pg.mouseUp(button=button, _pause=False)
                except Exception:
                    pass
            self._buttons_down.clear()

    def run(self) -> None:
        last = None
        while True:
            time.sleep(self._period)
            tgt = self._target
            if not (self._enabled and self._pg and tgt):
                last = None  # re-send the position when control is switched on again
                continue
            x = int(min(max(tgt[0], 0), self._size[0] - 1)) + self._origin[0]
            y = int(min(max(tgt[1], 0), self._size[1] - 1)) + self._origin[1]
            if (x, y) != last:
                try:
                    self._pg.moveTo(x, y, _pause=False)
                except Exception:
                    pass
                last = (x, y)
