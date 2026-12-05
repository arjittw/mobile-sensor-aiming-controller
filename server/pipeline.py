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
    GRAVITY_WEIGHT_PX_PER_DEG = 0.2  # score = reproj_px + weight * (gravity disagreement in degrees)
    JUMP_REJECT_M = 1.0  # a new position further than this from the last one is suspicious ...
    JUMP_ACCEPT_AFTER = 5  # ... until it was seen this many frames in a row
    MEMORY_S = 3.0  # how long the last position is trusted as reference for the labelling choice

    def __init__(self) -> None:
        self._detector = None
        self._dict = None
        self._build_aruco()
        self.prior_position_h = np.array([0.0, -2.0, -0.2])  # expected standing position (set by main.py)
        self._last_pos: Optional[np.ndarray] = None
        self._last_t = 0.0
        self._reject_run = 0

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
        self._last_pos, self._reject_run = None, 0  # the old position belonged to the old marker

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
        self, frame_bgr: np.ndarray, q_at_capture: Optional[np.ndarray] = None, screen_angle: int = 0
    ) -> VisionResult:
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        img_pts, info = self._detect(frame_bgr, vis)
        res = VisionResult(annotated=vis, info=info)
        if img_pts is None:
            return res
        K, D, guessed = self._intrinsics(w, h)
        try:
            self._estimate(img_pts, K, D, q_at_capture, screen_angle, res, vis)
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

    def _evaluate(self, obj, img, rv, tv, K, D, R_d2e: Optional[np.ndarray]) -> Optional[dict]:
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
        tilt = 0.0
        yaw = None
        if R_d2e is not None:
            # Rz(yaw) = (device->H from vision) * (device->ENU from IMU)^T ; a perfect pose gives a pure rotation about Z
            M = R_ch @ CAM_FROM_DEVICE @ R_d2e.T
            tilt = float(np.degrees(np.arccos(np.clip(M[2, 2], -1.0, 1.0))))
            yaw = float(np.arctan2(M[1, 0], M[0, 0]))
        return {
            "obj": obj,
            "rv": rv,
            "tv": tv,
            "err": err,
            "pos": R_mh @ cam_m + self.MARKER_POSITION_H,
            "tilt": tilt,
            "yaw": yaw,
            "score": err + (self.GRAVITY_WEIGHT_PX_PER_DEG * tilt if R_d2e is not None else 0.0),
        }

    def _reference_position(self, now: float) -> np.ndarray:
        if self._last_pos is not None and now - self._last_t < self.MEMORY_S:
            return self._last_pos
        return self.prior_position_h

    def _estimate(self, img, K, D, q_at_capture, screen_angle, res: VisionResult, vis: np.ndarray) -> None:
        now = time.time()
        h, w = vis.shape[:2]
        # Gravity / heading checks need to know how the camera sits in the phone: only known for the upright portrait stream.
        R_d2e = quat_to_matrix(q_at_capture) if (q_at_capture is not None and int(screen_angle) % 360 == 0) else None

        per_labelling = []
        for obj in self._object_variants():
            cands = [self._evaluate(obj, img, rv, tv, K, D, R_d2e) for rv, tv in self._solve(obj, img, K, D)]
            cands = [c for c in cands if c is not None]
            if cands:
                per_labelling.append(min(cands, key=lambda c: c["score"]))
        if not per_labelling:
            res.info += " | no valid pose"
            return
        if len(per_labelling) > 1:  # ambiguous chessboard labelling -> closest to where we expect the user
            ref = self._reference_position(now)
            best = min(per_labelling, key=lambda c: float(np.linalg.norm(c["pos"] - ref)))
        else:
            best = per_labelling[0]

        # polish with Levenberg-Marquardt, keep it only if it really is better
        try:
            rv2, tv2 = cv2.solvePnPRefineLM(best["obj"], img, K, D, best["rv"].copy(), best["tv"].copy())
            ref_c = self._evaluate(best["obj"], img, rv2, tv2, K, D, R_d2e)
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
        pos = best["pos"]
        if self._last_pos is not None and now - self._last_t < self.MEMORY_S:
            if float(np.linalg.norm(pos - self._last_pos)) > self.JUMP_REJECT_M:
                self._reject_run += 1
                if self._reject_run < self.JUMP_ACCEPT_AFTER:
                    res.info += f" | jump {np.linalg.norm(pos - self._last_pos):.2f} m ignored ({self._reject_run})"
                    return
        self._reject_run = 0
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

    def __init__(self, screen: ScreenConfig, default_position=(0.0, -2.0, -0.2), smoothing: float = 0.35):
        self.screen = screen
        self._lock = threading.Lock()
        self._default_pos = np.array(default_position, dtype=float)
        self._pos: Optional[np.ndarray] = None
        self._pos_time = 0.0
        self.yaw_offset = 0.0  # rad, rotates ENU heading into the screen frame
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

    def set_vision_yaw(self, yaw_rad: float, weight: float = 0.15) -> None:
        """Heading offset measured by vision (see VisionResult.yaw_offset_rad). Blended on the circle, so it also
        works as drift correction for a gyro-only (relative) orientation source."""
        with self._lock:
            err = np.arctan2(np.sin(yaw_rad - self.yaw_offset), np.cos(yaw_rad - self.yaw_offset))
            self.yaw_offset = float(self.yaw_offset + weight * err)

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
            if self._filter is not None:
                self._filter.reset()
        deg = float(np.degrees(self.yaw_offset))
        print(f"[aim] calibrated, yaw offset = {deg:.1f} deg")
        if self.on_calibrated is not None:
            self.on_calibrated(deg)

    def set_yaw_offset_deg(self, deg: Optional[float]) -> None:
        """Load a stored calibration (None = this camera was never calibrated -> reset to 0)."""
        with self._lock:
            self.yaw_offset = float(np.radians(deg)) if deg is not None else 0.0
            if self._filter is not None:
                self._filter.reset()

    # ---- maths
    def _current_position(self) -> np.ndarray:
        # The last vision fix stays valid while the marker is out of view (the user rarely walks while aiming);
        # AimState.position_age_s tells the GUI how old it is. A new screen/marker config drops it.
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
        self._down = False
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

    def set_geometry(self, px_w: int, px_h: int, origin: tuple[int, int] = (0, 0)) -> None:
        """Size of the target display and where its top-left corner sits in the OS desktop."""
        self._size = (px_w, px_h)
        self._origin = origin

    def set_target(self, x: float, y: float) -> None:
        self._target = (x, y)

    def button(self, down: bool) -> None:
        if not down:
            self.release()
            return
        if not (self._enabled and self._pg):
            return
        with self._io_lock:
            if not self._down:
                try:
                    self._pg.mouseDown(_pause=False)
                    self._down = True
                except Exception:
                    pass

    def release(self) -> None:
        """Let go of the button if it is held (safe to call at any time)."""
        with self._io_lock:
            if self._down and self._pg:
                try:
                    self._pg.mouseUp(_pause=False)
                except Exception:
                    pass
            self._down = False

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
