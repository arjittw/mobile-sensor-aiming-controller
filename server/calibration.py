"""Camera-intrinsics calibration with a chessboard, driven entirely by the phone's live video.

The user selects a camera on the phone, holds it over the chessboard and slowly moves / tilts it.
This module watches the incoming JPEG frames and

  * detects the board in every frame (cv2.findChessboardCornersSB),
  * decides per frame whether it is a GOOD shot (see `Tuning` + `Calibrator._process`):
        found      - all inner corners visible
        size       - board covers enough of the image
        exposure   - not too dark / blown out
        sharp      - edge sharpness (scale + contrast independent) vs. the recent best frames
        steady     - corners barely moved between consecutive frames (hovering, no motion blur)
        new        - the pose differs from every shot already taken (and a short cooldown passed)
  * keeps ~30 such shots, then runs cv2.calibrateCamera, throws away the worst views (per-view
    reprojection error outliers), re-fits and writes camera_matrix / dist_coeffs into the profile
    of THAT camera (server/calibration/<camera-key>.json, see profiles.py).

Runs in its own thread, fed by `offer()` (cheap, called from the network thread) - it works with or
without the OpenCV GUI, and it always works on the newest frame only.

State is exposed as one JSON-able dict by `status()` (polled by the phone ~6x/s).
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from config_store import MarkerSpec


# --------------------------------------------------------------------------- tuning
@dataclass
class Tuning:
    target: int = 30  # shots to collect
    min_to_finish: int = 12  # "finish now" needs at least this many
    min_keep: int = 10  # outlier pruning never goes below this
    detect_max_side: int = 960  # corner detection runs on a downscaled copy (then refined at full res)
    min_area_frac: float = 0.05  # board (corner hull) must cover this fraction of the frame
    min_contrast: float = 35.0  # gray levels between white and black squares
    exposure_range: tuple[float, float] = (35.0, 225.0)  # mean gray inside the board
    sharp_abs_min: float = 0.07  # edge sharpness floor (see _sharpness; ~0.5 = razor sharp step)
    sharp_rel_min: float = 0.60  # ... and at least this fraction of the recent 90th percentile
    max_speed_frac: float = 0.05  # corner speed limit, fraction of image width per second
    steady_frames: int = 2  # consecutive calm frames required
    min_gap_s: float = 0.7  # cooldown between two accepted shots
    min_pose_dist_frac: float = 0.04  # mean quad-corner distance (fraction of diagonal) to every earlier shot
    tilt_thresh: float = 0.10  # perspective foreshortening metric above which a view counts as "tilted"


GATE_ORDER = ("found", "size", "exposure", "sharp", "steady", "new")
GATE_TEXT = {
    "found": "Board not found - all {cols}x{rows} inner corners must be visible",
    "size": "Board too small in the frame - move closer",
    "exposure": "Lighting problem - too dark or glare on the board",
    "sharp": "Blurry - hold still / wait for focus",
    "steady": "Moving - hold still for a moment",
    "new": "Too similar to a shot already taken - move or tilt",
}
REJECT_KEYS = {"size": "small", "exposure": "exposure", "sharp": "blurry", "steady": "moving", "new": "similar"}


@dataclass
class Shot:
    corners: np.ndarray  # (N,1,2) float32, full-res pixels
    quad: np.ndarray  # (4,2) outer corners, normalised by the image diagonal (pose descriptor)
    cells: np.ndarray  # (9,) how many of the board's corners fall in each cell of a 3x3 image grid
    area_frac: float
    tilt: float
    sharp: float
    thumb: bytes


@dataclass
class Session:
    id: int
    board: MarkerSpec
    target: int
    started: float = field(default_factory=time.time)
    phase: str = "collecting"  # collecting | computing | done | error
    camera_key: Optional[str] = None
    camera: Optional[dict] = None
    size: Optional[tuple[int, int]] = None  # (w, h) of the decoded frames
    shots: list[Shot] = field(default_factory=list)
    message: str = "Point the camera at the board"
    finish_req: bool = False
    rejects: dict[str, int] = field(default_factory=lambda: {"blurry": 0, "moving": 0, "small": 0, "exposure": 0, "similar": 0})
    events: deque = field(default_factory=lambda: deque(maxlen=8))
    accepted_seq: int = 0
    live: dict = field(default_factory=dict)
    live_seq: int = 0
    result: Optional[dict] = None
    # per-frame running state
    sharp_hist: deque = field(default_factory=lambda: deque(maxlen=60))
    prev_corners: Optional[np.ndarray] = None
    prev_t: float = 0.0
    steady_run: int = 0
    last_accept: float = 0.0
    last_frame_wall: float = 0.0


def summarize_profile(prof: Optional[dict]) -> Optional[dict]:
    """Small JSON-able description of a camera profile file (None if the camera has no intrinsics yet)."""
    if not prof or not prof.get("camera_matrix"):
        return None
    c = prof.get("calibration") or {}
    k = prof["camera_matrix"]
    return {
        "key": prof.get("key"),
        "name": prof.get("name"),
        "zoom": prof.get("zoom"),
        "rms": c.get("rms"),
        "rating": c.get("rating"),
        "views": c.get("views_used"),
        "image_size": c.get("image_size"),
        "date": c.get("date"),
        "fx": k[0][0],
        "fy": k[1][1],
        "cx": k[0][2],
        "cy": k[1][2],
    }


# --------------------------------------------------------------------------- calibrator
class Calibrator:
    def __init__(self, state: Any, tuning: Optional[Tuning] = None) -> None:
        self.state = state  # pipeline.SharedState (duck-typed: camera, camera_key, profiles, ...)
        self.t = tuning or Tuning()
        self._lock = threading.Lock()
        self._ev = threading.Event()
        self._latest = None  # newest RawFrame (only while a session is collecting)
        self._s: Optional[Session] = None
        self._next_id = 1
        self._last_result: Optional[dict] = None
        threading.Thread(target=self._run, name="calibrator", daemon=True).start()

    # ------------------------------------------------------------------ control (network thread)
    @property
    def wants_frames(self) -> bool:
        s = self._s
        return s is not None and s.phase == "collecting"

    def offer(self, frame) -> None:
        with self._lock:
            self._latest = frame
        self._ev.set()

    def start(self, board: MarkerSpec, target: Optional[int] = None) -> None:
        if board.type != "chessboard":
            raise ValueError(f"marker '{board.id}' is not a chessboard")
        cols, rows = board.inner_corners
        if cols < 3 or rows < 3 or board.square_size_m <= 0:
            raise ValueError("chessboard config needs inner_corners >= 3x3 and square_size_m > 0")
        tgt = int(target or self.t.target)
        tgt = max(self.t.min_to_finish, min(80, tgt))
        with self._lock:
            self._s = Session(id=self._next_id, board=board, target=tgt)
            self._next_id += 1
            self._latest = None
        print(f"[calib] session {self._s.id}: chessboard {cols}x{rows}, {board.square_size_m * 1000:g} mm, target {tgt} shots")

    def cancel(self) -> None:
        with self._lock:
            if self._s is not None:
                print(f"[calib] session {self._s.id} closed")
            self._s = None
            self._latest = None

    def finish(self) -> None:
        with self._lock:
            s = self._s
            if s is None or s.phase != "collecting":
                raise ValueError("no calibration is collecting")
            if len(s.shots) < self.t.min_to_finish:
                raise ValueError(f"need at least {self.t.min_to_finish} shots (have {len(s.shots)})")
            s.finish_req = True
        self._ev.set()

    def thumb(self, i: int) -> Optional[bytes]:
        s = self._s
        if s is None or not (0 <= i < len(s.shots)):
            return None
        return s.shots[i].thumb

    # ------------------------------------------------------------------ status (network thread)
    def status(self) -> dict:
        st = self.state
        info = st.camera or {}
        key = st.camera_key
        existing = summarize_profile(st.profiles.load(key)) if (st.profiles and key) else None
        with self._lock:
            s = self._s
            now = time.time()
            out: dict = {
                "phase": s.phase if s else "idle",
                "video": {
                    "connected": bool(st.video_connected),
                    "age_s": round(now - s.last_frame_wall, 2) if s and s.last_frame_wall else None,
                },
                "camera": {"key": key, "name": info.get("name"), "zoom": info.get("zoom")} if key else None,
                "existing": existing,
            }
            if s is None:
                return out
            cols, rows = s.board.inner_corners
            out.update(
                session=s.id,
                target=s.target,
                count=len(s.shots),
                min_to_finish=self.t.min_to_finish,
                message=s.message,
                hint=self._hint(s),
                board={"id": s.board.id, "name": s.board.name, "cols": cols, "rows": rows, "square_mm": s.board.square_size_m * 1000},
                size=list(s.size) if s.size else None,
                live=s.live,
                live_seq=s.live_seq,
                accepted_seq=s.accepted_seq,
                events=list(s.events),
                rejects=dict(s.rejects),
                coverage=self._coverage(s),
                tilted=sum(1 for x in s.shots if x.tilt >= self.t.tilt_thresh),
                result=s.result,
            )
            return out

    # ------------------------------------------------------------------ worker thread
    def _run(self) -> None:
        while True:
            self._ev.wait(0.5)
            self._ev.clear()
            with self._lock:
                s, frame, self._latest = self._s, self._latest, None
            if s is None or s.phase != "collecting":
                continue
            try:
                if s.finish_req:
                    self._compute(s)
                elif frame is not None:
                    self._process(s, frame)
            except Exception as e:  # never let the thread die
                import traceback

                traceback.print_exc()
                with self._lock:
                    if self._s is s:
                        s.message = f"internal error: {e}"

    # ---- per frame
    def _process(self, s: Session, frame) -> None:
        t = self.t
        st = self.state
        img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        h, w = img.shape[:2]
        with self._lock:
            if self._s is not s:
                return
            s.last_frame_wall = time.time()
            # the session belongs to ONE camera + ONE resolution (intrinsics are specific to both)
            if s.camera_key is None and st.camera_key:
                s.camera_key, s.camera = st.camera_key, dict(st.camera or {})
            elif s.camera_key and st.camera_key and st.camera_key != s.camera_key:
                s.phase, s.message = "error", "The camera changed during calibration - start again."
                s.result = {"ok": False, "error": s.message}
                return
            if s.size is None:
                s.size = (w, h)
            elif s.size != (w, h):
                s.shots.clear()
                s.size = (w, h)
                s.prev_corners, s.steady_run = None, 0
                s.events.append({"kind": "info", "text": f"Resolution changed to {w}x{h} - shots cleared"})
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cols, rows = s.board.inner_corners
        diag = math.hypot(w, h)

        corners = self._detect(gray, (cols, rows))
        live: dict = {"found": corners is not None, "ok": False, "gates": {}}
        accepted: Optional[Shot] = None
        reason = "found"
        if corners is None:
            s.prev_corners, s.steady_run = None, 0
        else:
            grid = corners.reshape(rows, cols, 2)
            quad_px = np.array([grid[0, 0], grid[0, cols - 1], grid[rows - 1, cols - 1], grid[rows - 1, 0]], np.float32)
            area_frac = float(cv2.contourArea(quad_px)) / float(w * h)
            lo = np.clip(quad_px.min(axis=0).astype(int) - 4, 0, [w - 1, h - 1])
            hi = np.clip(quad_px.max(axis=0).astype(int) + 4, 1, [w, h])
            roi = gray[lo[1] : hi[1], lo[0] : hi[0]]
            sharp, contrast = self._sharpness(roi)
            mean_g = float(roi.mean()) if roi.size else 0.0
            # motion between consecutive frames, in px/s (capture timestamps from the phone)
            speed = math.inf
            if s.prev_corners is not None and s.prev_corners.shape == corners.shape:
                dt = max((frame.t_phone_ms - s.prev_t) / 1000.0, 1e-3)
                speed = float(np.mean(np.linalg.norm(corners - s.prev_corners, axis=2))) / dt
            s.prev_corners, s.prev_t = corners, frame.t_phone_ms
            calm = speed <= t.max_speed_frac * w
            s.steady_run = s.steady_run + 1 if calm else 0
            ref = float(np.percentile(s.sharp_hist, 90)) if len(s.sharp_hist) >= 5 else None
            s.sharp_hist.append(sharp)

            gates = {
                "found": True,
                "size": area_frac >= t.min_area_frac,
                "exposure": contrast >= t.min_contrast and t.exposure_range[0] <= mean_g <= t.exposure_range[1],
                "sharp": sharp >= t.sharp_abs_min and (ref is None or sharp >= t.sharp_rel_min * ref),
                "steady": s.steady_run >= t.steady_frames,
                "new": True,
            }
            quad_n = quad_px / diag
            tilt = self._tilt(quad_px, (cols - 1) / (rows - 1))
            if all(gates[k] for k in GATE_ORDER[:-1]):
                too_soon = time.time() - s.last_accept < t.min_gap_s
                dup = any(float(np.mean(np.linalg.norm(quad_n - o.quad, axis=1))) < t.min_pose_dist_frac for o in s.shots)
                gates["new"] = not dup  # a plain cooldown is not a quality problem -> keep it green
                if not dup and not too_soon:
                    accepted = Shot(
                        corners=corners.copy(),
                        quad=quad_n,
                        cells=self._cells(corners, w, h),
                        area_frac=area_frac,
                        tilt=tilt,
                        sharp=sharp,
                        thumb=self._thumb(img, (cols, rows), corners),
                    )
            reason = next((k for k in GATE_ORDER if not gates[k]), "")
            live.update(
                gates=gates,
                ok=all(gates.values()),
                quad=(quad_px / [w, h]).round(4).tolist(),
                corners=(corners.reshape(-1, 2) / [w, h]).round(4).tolist(),
                sharp=round(sharp, 3),
                speed=None if math.isinf(speed) else round(speed / w, 3),
                tilt=round(tilt, 3),
            )

        with self._lock:
            if self._s is not s:
                return
            s.live, s.live_seq = live, s.live_seq + 1
            if corners is None:
                s.message = GATE_TEXT["found"].format(cols=cols, rows=rows)
            elif accepted is not None:
                s.shots.append(accepted)
                s.last_accept = time.time()
                s.accepted_seq += 1
                n = len(s.shots)
                s.events.append({"kind": "accepted", "n": n, "text": f"Shot {n} captured (tilt {accepted.tilt * 100:.0f}%, sharpness {accepted.sharp:.2f})"})
                s.message = f"Captured {n}/{s.target}"
            elif reason:
                s.rejects[REJECT_KEYS[reason]] += 1
                s.message = GATE_TEXT[reason]
            else:
                s.message = "Hold still..."
            done = len(s.shots) >= s.target
        if done:
            self._compute(s)

    # ---- detection / metrics
    def _detect(self, gray: np.ndarray, pattern: tuple[int, int]) -> Optional[np.ndarray]:
        h, w = gray.shape
        scale = min(1.0, self.t.detect_max_side / max(h, w))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
        try:
            ok, c = cv2.findChessboardCornersSB(small, pattern, flags)
        except cv2.error:
            return None
        if not ok or c is None:
            return None
        c = np.ascontiguousarray(c, dtype=np.float32).reshape(-1, 1, 2)  # OpenCV 4 gives (N,1,2), 5 gives (N,2)
        if scale < 1.0:  # refine on the full-resolution image
            c /= scale
            sq = float(np.linalg.norm(c[1, 0] - c[0, 0]))
            win = int(np.clip(sq * 0.35, 3, 12))
            c = cv2.cornerSubPix(gray, c, (win, win), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        return c

    @staticmethod
    def _sharpness(roi: np.ndarray) -> tuple[float, float]:
        """(edge sharpness, contrast). Sharpness = mean of the strongest 5 % Sobel responses / (white-black contrast):
        independent of board distance and lighting, high for a crisp image, falls quickly with blur."""
        if roi.size < 100:
            return 0.0, 0.0
        r = roi.astype(np.float32)
        lo, hi = np.percentile(r, [2, 98])
        contrast = float(hi - lo)
        if contrast < 1:
            return 0.0, contrast
        gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        mag = np.sqrt(gx * gx + gy * gy).ravel()
        k = max(10, mag.size // 20)
        top = float(np.partition(mag, mag.size - k)[mag.size - k :].mean())
        return top / contrast, contrast

    @staticmethod
    def _cells(corners: np.ndarray, w: int, h: int) -> np.ndarray:
        p = corners.reshape(-1, 2)
        cx = np.clip((p[:, 0] / w * 3).astype(int), 0, 2)
        cy = np.clip((p[:, 1] / h * 3).astype(int), 0, 2)
        return np.bincount(cy * 3 + cx, minlength=9)

    @staticmethod
    def _tilt(q: np.ndarray, expected_aspect: float) -> float:
        """How strongly the board is foreshortened (0 = fronto-parallel). Uses opposite-edge ratios and the known aspect."""
        top, bottom = np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2])
        left, right = np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])
        if min(top, bottom, left, right) < 1e-3:
            return 0.0
        aspect = ((top + bottom) / 2) / ((left + right) / 2)
        a = max(aspect / expected_aspect, expected_aspect / aspect) - 1.0
        return float(max(abs(top / bottom - 1), abs(left / right - 1), a))

    @staticmethod
    def _thumb(img: np.ndarray, pattern: tuple[int, int], corners: np.ndarray) -> bytes:
        vis = img.copy()
        cv2.drawChessboardCorners(vis, pattern, corners, True)
        sc = 200.0 / vis.shape[1]
        vis = cv2.resize(vis, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else b""

    # ---- guidance
    COVER_FULL = 60  # corner points in one image cell that count as "well covered"

    def _coverage(self, s: Session) -> list[float]:
        """3x3 image grid, 0..1 per cell: how well the board's corners have covered it (lens distortion needs the edges)."""
        tot = np.zeros(9)
        for x in s.shots:
            tot += x.cells
        return [round(float(min(1.0, v / self.COVER_FULL)), 2) for v in tot]

    def _hint(self, s: Session) -> str:
        n = len(s.shots)
        if s.phase == "computing":
            return "Calibrating - this takes a few seconds..."
        if n < 3:
            return "Hold the phone over the board, then move slowly. Shots are taken automatically."
        tilted = sum(1 for x in s.shots if x.tilt >= self.t.tilt_thresh)
        if n >= 6 and tilted < 0.3 * n:
            return "Tilt the phone (about 20-40 degrees, every direction). Angled views fix the focal length."
        cov = self._coverage(s)
        names = ["top-left", "top", "top-right", "left", "centre", "right", "bottom-left", "bottom", "bottom-right"]
        weak = [i for i, c in enumerate(cov) if c < 0.35]
        if n >= 5 and weak:
            i = sorted(weak, key=lambda j: (j == 4, cov[j]))[0]  # edges/corners first: they constrain the distortion most
            return f"Bring the board towards the {names[i]} of the picture."
        areas = [x.area_frac for x in s.shots]
        if n >= 8 and max(areas) < 1.6 * min(areas):
            return "Vary the height: some shots closer, some further away."
        return "Good - keep moving slowly and tilting."

    # ------------------------------------------------------------------ the actual calibration
    def _compute(self, s: Session) -> None:
        with self._lock:
            if self._s is not s:
                return
            s.phase, s.message, s.finish_req = "computing", "Calibrating...", False
            shots, size, board = list(s.shots), s.size, s.board
            cam_key, cam = s.camera_key or self.state.camera_key, dict(s.camera or self.state.camera or {})
        try:
            res = self._calibrate(shots, size, board)  # type: ignore[arg-type]
            res["tilted_views"] = sum(1 for x in shots if x.tilt >= self.t.tilt_thresh)
            if res["ok"] and res["tilted_views"] < max(2, 0.15 * res["views_used"]):
                res["warnings"].append("Almost no tilted views - the focal length may be inaccurate. Run again with more angled shots.")
            self._save(res, cam_key, cam, size, board)  # type: ignore[arg-type]
            phase = "done" if res["ok"] else "error"
            msg = (
                f"Saved to calibration/{cam_key}.json - RMS {res['rms']:.2f}px ({res['rating']})"
                if res.get("saved")
                else res.get("error", "Calibration failed")
            )
        except Exception as e:
            import traceback

            traceback.print_exc()
            res, phase, msg = {"ok": False, "error": f"calibration failed: {e}"}, "error", f"calibration failed: {e}"
        with self._lock:
            if self._s is not s:
                return
            s.phase, s.message, s.result = phase, msg, res
            self._last_result = res
        print(f"[calib] {msg}")

    def _calibrate(self, shots: list[Shot], size: tuple[int, int], board: MarkerSpec) -> dict:
        w, h = size
        cols, rows = board.inner_corners
        objp = np.zeros((rows * cols, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * board.square_size_m
        keep = list(range(len(shots)))
        dropped: list[dict] = []
        px_scale = max(1.0, max(w, h) / 1280.0)  # error thresholds are in pixels -> scale with resolution

        def fit(idx: list[int], flags: int):
            obj = [objp] * len(idx)
            img = [shots[i].corners for i in idx]
            rms, K, d, _, _, _, _, per = cv2.calibrateCameraExtended(obj, img, (w, h), None, None, flags=flags)
            return float(rms), K, d, np.asarray(per, float).ravel()

        base = cv2.CALIB_ZERO_TANGENT_DIST  # phone lenses: tangential terms are noise
        # 1) prune outlier views (wrong corner order, motion blur that slipped through, ...)
        for _ in range(12):
            rms, K, d, per = fit(keep, base)
            med = float(np.median(per))
            worst = int(np.argmax(per))
            if len(keep) <= self.t.min_keep or per[worst] <= max(2.0 * med, 0.6 * px_scale):
                break
            dropped.append({"index": keep[worst], "err": round(float(per[worst]), 3)})
            keep.pop(worst)
        # 2) fixing k3 is more stable unless the lens really needs it (ultra-wide): keep the simpler model if it fits as well
        rms_fix, K_fix, d_fix, per_fix = fit(keep, base | cv2.CALIB_FIX_K3)
        if rms_fix <= rms * 1.10 + 0.02 * px_scale:
            rms, K, d, per, model = rms_fix, K_fix, d_fix, per_fix, "k1,k2 (k3 fixed)"
        else:
            model = "k1,k2,k3"

        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        warnings: list[str] = []
        if abs(fx / fy - 1) > 0.03:
            warnings.append(f"fx and fy differ by {abs(fx / fy - 1) * 100:.1f}% - unusual for a phone camera (too little tilt variety?)")
        if abs(cx - w / 2) > 0.15 * w or abs(cy - h / 2) > 0.15 * h:
            warnings.append("The principal point is far from the image centre - the fit may be unreliable.")
        plausible = 0.4 * max(w, h) < fx < 3.0 * max(w, h)
        if not plausible:
            warnings.append("The focal length looks implausible for the image size.")
        r = rms / px_scale
        rating = "excellent" if r <= 0.5 else "good" if r <= 1.0 else "fair" if r <= 2.0 else "poor"
        ok = rating != "poor" and plausible
        out = {
            "ok": ok,
            "rms": round(rms, 4),
            "rating": rating,
            "model": model,
            "views_total": len(shots),
            "views_used": len(keep),
            "views_dropped": dropped,
            "per_view_err": [round(float(e), 3) for e in per],
            "fx": round(fx, 3),
            "fy": round(fy, 3),
            "cx": round(cx, 3),
            "cy": round(cy, 3),
            "dist": [round(float(v), 6) for v in d.ravel()],
            "image_size": [w, h],
            "hfov_deg": round(math.degrees(2 * math.atan(w / (2 * fx))), 1),
            "warnings": warnings,
            "saved": False,
            "_K": K.tolist(),
        }
        if not ok:
            out["error"] = (
                f"Calibration quality is poor (RMS {rms:.2f}px) - nothing was saved. Retake with a flatter board, "
                "better light and slower, more varied (tilted) movement."
                if rating == "poor"
                else "The result is implausible - nothing was saved."
            )
        return out

    def _save(self, res: dict, key: Optional[str], cam: dict, size: tuple[int, int], board: MarkerSpec) -> None:
        K = res.pop("_K")
        if not res["ok"]:
            return
        st = self.state
        if st.profiles is None or not key:
            res["warnings"].append("No camera has announced itself yet - the result was not written to a profile file.")
            res["ok"] = False
            res["error"] = "Could not save: unknown camera."
            return
        prof = st.profiles.update(
            key,
            name=cam.get("name"),
            zoom=cam.get("zoom"),
            width=size[0],
            height=size[1],
            camera_matrix=K,
            dist_coeffs=res["dist"],
            calibration={
                "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rms": res["rms"],
                "rating": res["rating"],
                "model": res["model"],
                "views_used": res["views_used"],
                "views_total": res["views_total"],
                "image_size": [size[0], size[1]],
                "hfov_deg": res["hfov_deg"],
                "board": {"inner_corners": list(board.inner_corners), "square_size_m": board.square_size_m, "id": board.id},
            },
        )
        res["saved"] = True
        res["profile_key"] = key
        res["profile_file"] = f"calibration/{key}.json"
        if st.camera_key == key:  # the main loop re-reads the intrinsics when this changes
            st.profile = prof
            st.profile_version += 1
