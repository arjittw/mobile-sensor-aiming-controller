"""End-to-end: vision position + vision heading + IMU orientation -> aim point, compared with the true ray. No manual calibrate."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_pipeline as T, stress_sim as S
from pipeline import AimEngine, CAM_FROM_DEVICE, ScreenConfig, VisionTracker, rot_z

rng = np.random.default_rng(3)
tr = VisionTracker(); tr.CAMERA_MATRIX, tr.DIST_COEFFS = T.K.copy(), np.zeros(5)
tr.configure(T.marker_spec("chessboard", inner_corners=(7, 7), square_size_m=0.0425), tuple(S.MARKER))
tr.prior_position_h = np.array([0.0, -2.0, -0.2])
scr = ScreenConfig(0.531, 0.299, 1920, 1080)
eng = AimEngine(scr, default_position=(0, -2, -0.2), smoothing=1.0)
canvas, corners = T.chess_canvas(7, 7, 0.0425)
errs = []
for i in range(40):
    p = S.MARKER + np.array([rng.uniform(-.2, .2), rng.uniform(-.15, .15), 0.84 + rng.uniform(-.1, .1)])
    # camera looks down; aim axis (device +Y = image up) points at a random screen spot
    spot = np.array([rng.uniform(-.25, .25), 0.0, rng.uniform(-.12, .12)])
    up = (spot - p) / np.linalg.norm(spot - p)  # wanted device +Y
    cam_fwd = np.array([0, 0, -1.0]); cam_fwd = cam_fwd - up * np.dot(cam_fwd, up); cam_fwd /= np.linalg.norm(cam_fwd)
    right = np.cross(cam_fwd, up)  # cam x = down x fwd = fwd x up
    R_ch = np.stack([right / np.linalg.norm(right), -up, cam_fwd], axis=1)
    frame = T.render_plane(corners, canvas, S.MARKER, 0.0, p, R_ch)
    frame = np.clip(frame.astype(np.float32) + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
    R_d2e = rot_z(-S.TRUE_YAW) @ (R_ch @ CAM_FROM_DEVICE) @ S.rot_small(0.5)
    q = T.matrix_to_quat(R_d2e)
    res = tr.process(frame, q, 0, yaw_ref=eng.yaw_reference())
    if res.phone_position is None:
        continue
    eng._pos = None  # sim teleports every frame; a real user moves slowly, so let the low-pass settle
    eng.set_phone_position(res.phone_position)
    eng.set_vision_yaw(res.yaw_offset_rad, tilt_deg=res.tilt_residual_deg)
    for _ in range(3): eng.on_orientation(q)
    got = np.array(eng.state.hit_px); true = np.array([(spot[0] / scr.width_m + .5) * 1920, (.5 - spot[2] / scr.height_m) * 1080])
    errs.append(np.linalg.norm(got - true))
errs = np.array(errs)
print(f"{len(errs)} frames, aim error px: median {np.median(errs):.0f}, p95 {np.percentile(errs,95):.0f}, max {errs.max():.0f}  (1 deg at 0.85 m = {0.0148/0.531*1920:.0f} px)")
print("yaw locked at", np.degrees(eng.yaw_offset), "true", np.degrees(S.TRUE_YAW))
