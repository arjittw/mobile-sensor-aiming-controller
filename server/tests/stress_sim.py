"""Walking-user stress simulation (not a unit test): python tests/stress_sim.py
Renders the real 7x7 chessboard, walks a phone around above it with pixel + IMU noise, and reports how often the
position / perpendicular distance is wrong. Used to compare tracker versions."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_pipeline as T
from pipeline import AimEngine, CAM_FROM_DEVICE, ScreenConfig, VisionTracker, rot_z
from sensor_buffer import quat_to_matrix

rng = np.random.default_rng(7)
MARKER = np.array([0.0, -0.845, -1.04])
TRUE_YAW = np.radians(63.0)


def rot_small(deg):
    v = rng.normal(0, np.radians(deg), 3)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def run(mode: str, n=80, sq=0.0425, cols=7, rows=7):
    tr = VisionTracker()
    tr.CAMERA_MATRIX, tr.DIST_COEFFS = T.K.copy(), np.zeros(5)
    tr.configure(T.marker_spec("chessboard", inner_corners=(cols, rows), square_size_m=sq), tuple(MARKER))
    tr.prior_position_h = np.array([0.0, -2.0, -0.2])  # monitor.json default
    eng = AimEngine(ScreenConfig(0.531, 0.299, 1920, 1080), default_position=(0, -2, -0.2), smoothing=1.0)
    canvas, corners = T.chess_canvas(cols, rows, sq)
    bad = acc = none = 0
    errs, derrs = [], []
    p = MARKER + np.array([0.1, 0.1, 0.84])
    vel = np.zeros(3)
    for i in range(n):
        vel = 0.9 * vel + rng.normal(0, 0.012, 3) * np.array([1, 1, 0.2])
        p = p + vel
        p[0] = np.clip(p[0], -0.25, 0.25); p[1] = np.clip(p[1], MARKER[1] - 0.18, MARKER[1] + 0.18); p[2] = np.clip(p[2], -0.35, 0.05)
        # camera looks (almost) straight down, top edge towards the screen, phone yawed up to +-35 deg
        tgt = p + np.array([rng.normal(0, 0.05), rng.normal(0, 0.05), -0.8])
        R_ch = T.look_down_camera(p, tgt, roll_deg=rng.normal(0, 20))
        frame = T.render_plane(corners, canvas, MARKER, 0.0, p, R_ch)
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        R_d2e = rot_z(-TRUE_YAW) @ (R_ch @ CAM_FROM_DEVICE) @ rot_small(1.0)
        q = T.matrix_to_quat(R_d2e)
        kw = {}
        if mode == "new":
            kw["yaw_ref"] = eng.yaw_reference()
        res = tr.process(frame, q, 0, **kw)
        if res.phone_position is None:
            none += 1
            continue
        acc += 1
        e = float(np.linalg.norm(res.phone_position - p))
        errs.append(e); derrs.append(abs(res.distance_screen_m + p[1]))
        if mode == "new":
            eng.set_phone_position(res.phone_position)
            if res.yaw_offset_rad is not None:
                eng.set_vision_yaw(res.yaw_offset_rad, tilt_deg=res.tilt_residual_deg or 0.0)
        if e > 0.10:
            bad += 1
    errs = np.array(errs); derrs = np.array(derrs)
    print(f"{mode:4s}: frames {n}, accepted {acc}, no-fix {none}, WRONG(>10cm) {bad} ({100*bad/max(acc,1):.1f}%), "
          f"median err {np.median(errs)*100:.1f} cm, p95 {np.percentile(errs,95)*100:.1f} cm, "
          f"dist-to-screen p95 {np.percentile(derrs,95)*100:.1f} cm, max {derrs.max()*100:.0f} cm")


if __name__ == "__main__":
    for m in sys.argv[1:] or ["old"]:
        run(m)
