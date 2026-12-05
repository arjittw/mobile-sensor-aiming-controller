"""Offline tests for the vision / aiming maths - no phone, no screen, no mouse needed.

    cd server && python -m unittest discover -s tests -v

The vision tests render a marker as a camera at a KNOWN pose would see it, run VisionTracker on that picture and
compare the recovered phone position / distance / heading with the ground truth.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_store import MarkerSpec  # noqa: E402
from pipeline import AimEngine, CAM_FROM_DEVICE, OneEuroFilter, ScreenConfig, VisionTracker, rot_z  # noqa: E402

W, H = 1280, 960
K = np.array([[900.0, 0.0, W / 2], [0.0, 900.0, H / 2], [0.0, 0.0, 1.0]])


def look_down_camera(pos_h: np.ndarray, target_h: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """Camera->H rotation for a portrait phone held like a remote: image-up points towards the screen (+Y), looking at target."""
    fwd = target_h - pos_h
    fwd = fwd / np.linalg.norm(fwd)
    up_hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_hint)  # camera x = right
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)  # camera y = down  (z x x = y)
    R = np.stack([right, down, fwd], axis=1)
    return R @ rot_z_cam(np.radians(roll_deg))


def rot_z_cam(a: float) -> np.ndarray:  # roll about the optical axis
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def project(points_h: np.ndarray, cam_pos: np.ndarray, R_ch: np.ndarray) -> np.ndarray:
    pc = (R_ch.T @ (points_h - cam_pos).T).T
    uv = (K @ pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def marker_to_h(pts_m: np.ndarray, centre_h: np.ndarray, rot_deg: float) -> np.ndarray:
    return pts_m @ rot_z(np.radians(rot_deg)).T + centre_h


def render_plane(canvas_corners_m: np.ndarray, canvas: np.ndarray, centre_h, rot_deg, cam_pos, R_ch) -> np.ndarray:
    """canvas (BGR image of a flat target) -> what the camera sees. canvas_corners_m = marker-frame xy of canvas TL,TR,BR,BL."""
    ch, cw = canvas.shape[:2]
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32)
    pts3 = np.c_[canvas_corners_m, np.zeros(4)]
    dst = project(marker_to_h(pts3, centre_h, rot_deg), cam_pos, R_ch).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    bg = np.full((H, W, 3), 110, np.uint8)
    warped = cv2.warpPerspective(canvas, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=(110, 110, 110))
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), Hm, (W, H))
    bg[mask > 0] = warped[mask > 0]
    return bg


def aruco_canvas(size_m: float, marker_id: int = 0, px: int = 400, margin: int = 100):
    img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, px)
    canvas = np.full((px + 2 * margin, px + 2 * margin), 255, np.uint8)
    canvas[margin : margin + px, margin : margin + px] = img
    half = (px / 2 + margin) * size_m / px  # metres from marker centre to canvas edge
    corners = np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), corners


def chess_canvas(cols: int, rows: int, sq_m: float, px_per_sq: int = 60, margin_sq: float = 1.0):
    """(cols+1) x (rows+1) squares -> cols x rows inner corners."""
    nx, ny = cols + 1, rows + 1
    m = int(px_per_sq * margin_sq)
    img = np.full((ny * px_per_sq + 2 * m, nx * px_per_sq + 2 * m), 255, np.uint8)
    for r in range(ny):
        for c in range(nx):
            if (r + c) % 2 == 0:
                img[m + r * px_per_sq : m + (r + 1) * px_per_sq, m + c * px_per_sq : m + (c + 1) * px_per_sq] = 0
    hw = (nx * px_per_sq / 2 + m) * sq_m / px_per_sq
    hh = (ny * px_per_sq / 2 + m) * sq_m / px_per_sq
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), np.array([[-hw, hh], [hw, hh], [hw, -hh], [-hw, -hh]])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> [x, y, z, w]."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q


def marker_spec(kind: str, rot: float = 0.0, **kw) -> MarkerSpec:
    return MarkerSpec(id="t", name="t", type=kind, rotation_deg=rot, **kw)


class VisionGeometry(unittest.TestCase):
    def setUp(self):
        self.tracker = VisionTracker()
        self.tracker.CAMERA_MATRIX, self.tracker.DIST_COEFFS = K.copy(), np.zeros(5)
        self.marker_h = np.array([0.15, -2.4, -0.95])  # on the floor, 2.4 m from the screen, slightly right

    def _check(self, frame, truth, tol=0.05, q=None):
        res = self.tracker.process(frame, q)
        self.assertIsNotNone(res.phone_position, res.info)
        err = float(np.linalg.norm(res.phone_position - truth))
        self.assertLess(err, tol, f"position off by {err * 100:.1f} cm ({res.info})")
        self.assertAlmostEqual(res.distance_screen_m, -truth[1], delta=tol)
        return res

    def test_aruco_position_and_distance(self):
        size = 0.4
        self.tracker.configure(marker_spec("aruco", marker_size_m=size, marker_id=0), tuple(self.marker_h))
        canvas, corners = aruco_canvas(size)
        for pos in ([0.0, -3.0, -0.2], [0.5, -3.4, 0.1], [-0.4, -2.8, -0.1]):
            pos = np.array(pos)
            R = look_down_camera(pos, self.marker_h)
            frame = render_plane(corners, canvas, self.marker_h, 0.0, pos, R)
            self.tracker._last_pos = None  # these are independent shots, not one continuous walk
            res = self._check(frame, pos)
            print(f"  true {pos} -> est {np.round(res.phone_position, 3)}  err {np.linalg.norm(res.phone_position - pos) * 100:.1f} cm")

    def test_aruco_marker_rotated_on_floor(self):
        size = 0.4
        rot = 35.0
        self.tracker.configure(marker_spec("aruco", rot=rot, marker_size_m=size, marker_id=0), tuple(self.marker_h))
        canvas, corners = aruco_canvas(size)
        pos = np.array([0.2, -3.2, -0.15])
        R = look_down_camera(pos, self.marker_h)
        frame = render_plane(corners, canvas, self.marker_h, rot, pos, R)
        self._check(frame, pos)

    def test_wrong_marker_id_is_ignored(self):
        self.tracker.configure(marker_spec("aruco", marker_size_m=0.4, marker_id=7), tuple(self.marker_h))
        canvas, corners = aruco_canvas(0.4, marker_id=0)
        pos = np.array([0.0, -3.0, -0.2])
        frame = render_plane(corners, canvas, self.marker_h, 0.0, pos, look_down_camera(pos, self.marker_h))
        self.assertIsNone(self.tracker.process(frame, None).phone_position)

    def test_imu_gives_heading_offset_and_disambiguates(self):
        """Feed the IMU orientation a perfect phone would report; vision must recover the ENU->H yaw we used."""
        size = 0.4
        self.tracker.configure(marker_spec("aruco", marker_size_m=size, marker_id=0), tuple(self.marker_h))
        canvas, corners = aruco_canvas(size)
        pos = np.array([0.1, -3.0, -0.2])
        R_ch = look_down_camera(pos, self.marker_h, roll_deg=10)
        frame = render_plane(corners, canvas, self.marker_h, 0.0, pos, R_ch)
        true_yaw = np.radians(37.0)
        R_d2h = R_ch @ CAM_FROM_DEVICE  # device -> H
        R_d2e = rot_z(-true_yaw) @ R_d2h  # device -> ENU  (H = Rz(yaw) * ENU)
        q = matrix_to_quat(R_d2e)
        res = self._check(frame, pos, q=q)
        self.assertIsNotNone(res.yaw_offset_rad)
        diff = np.degrees(np.arctan2(np.sin(res.yaw_offset_rad - true_yaw), np.cos(res.yaw_offset_rad - true_yaw)))
        self.assertLess(abs(diff), 1.5, f"yaw off by {diff:.2f} deg")
        self.assertLess(res.tilt_residual_deg, 2.0)

    def test_chessboard_symmetric_board_uses_prior(self):
        cols, rows, sq = 7, 7, 0.0425 * 3  # big board so it is detectable from 3 m
        self.tracker.configure(marker_spec("chessboard", inner_corners=(cols, rows), square_size_m=sq), tuple(self.marker_h))
        canvas, corners = chess_canvas(cols, rows, sq)
        pos = np.array([0.1, -3.0, -0.2])
        self.tracker.prior_position_h = pos + np.array([0.1, 0.1, 0.0])  # "expected near here"
        frame = render_plane(corners, canvas, self.marker_h, 0.0, pos, look_down_camera(pos, self.marker_h))
        self._check(frame, pos, tol=0.08)

    def test_teleport_is_rejected_until_confirmed(self):
        size = 0.4
        self.tracker.configure(marker_spec("aruco", marker_size_m=size, marker_id=0), tuple(self.marker_h))
        canvas, corners = aruco_canvas(size)
        near = np.array([0.0, -3.0, -0.2])
        far = np.array([2.0, -3.5, -0.2])
        f_near = render_plane(corners, canvas, self.marker_h, 0.0, near, look_down_camera(near, self.marker_h))
        f_far = render_plane(corners, canvas, self.marker_h, 0.0, far, look_down_camera(far, self.marker_h))
        self.assertIsNotNone(self.tracker.process(f_near, None).phone_position)
        for _ in range(self.tracker.JUMP_ACCEPT_AFTER - 1):
            self.assertIsNone(self.tracker.process(f_far, None).phone_position)
        self.assertIsNotNone(self.tracker.process(f_far, None).phone_position)


class AimMath(unittest.TestCase):
    def make(self, smoothing=1.0, pos=(0.0, -2.0, 0.0)):
        e = AimEngine(ScreenConfig(1.0, 0.5, 2000, 1000), default_position=pos, smoothing=smoothing)
        return e

    @staticmethod
    def quat_pointing(yaw_deg: float, pitch_deg: float) -> np.ndarray:
        """Device->ENU quaternion whose +Y (top edge) points along heading `yaw` (0 = ENU +Y/North... here atan2 angle) and `pitch` up."""
        yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
        d = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])  # wanted +Y axis
        z_up = np.array([0.0, 0.0, 1.0])
        x = np.cross(d, z_up)
        x /= np.linalg.norm(x)
        z = np.cross(x, d)
        return matrix_to_quat(np.stack([x, d, z], axis=1))

    def test_pointing_at_centre_and_corners(self):
        e = self.make()
        e.on_orientation(self.quat_pointing(90, 0))  # straight along +Y, level, phone at z=0 -> screen centre
        px = e.state.hit_px
        self.assertAlmostEqual(px[0], 1000, delta=1)
        self.assertAlmostEqual(px[1], 500, delta=1)
        self.assertTrue(e.state.on_screen)
        self.assertAlmostEqual(e.state.distance_screen_m, 2.0)
        # 0.5 m to the right at 2 m distance
        e.on_orientation(self.quat_pointing(90 - np.degrees(np.arctan2(0.5, 2.0)), 0))
        self.assertAlmostEqual(e.state.hit_px[0], 2000, delta=2)
        # 0.25 m up
        e.on_orientation(self.quat_pointing(90, np.degrees(np.arctan2(0.25, 2.0))))
        self.assertAlmostEqual(e.state.hit_px[1], 0, delta=2)

    def test_pointing_away_gives_no_hit(self):
        e = self.make()
        e.on_orientation(self.quat_pointing(-90, 0))
        self.assertIsNone(e.state.hit_px)

    def test_vision_position_changes_the_hit(self):
        e = self.make()
        q = self.quat_pointing(90, 0)
        e.set_phone_position(np.array([0.5, -2.0, 0.0]))  # user stands 0.5 m right, still looks straight ahead
        e.on_orientation(q)
        self.assertAlmostEqual(e.state.hit_px[0], 2000, delta=2)
        self.assertFalse(e.state.position_is_default)

    def test_calibrate_fixes_unknown_heading(self):
        e = self.make()
        e.on_orientation(self.quat_pointing(20, 0))  # sensor world is rotated by an unknown angle
        e.calibrate()
        e.on_orientation(self.quat_pointing(20, 0))
        self.assertAlmostEqual(e.state.hit_px[0], 1000, delta=1)

    def test_vision_yaw_blends_on_the_circle(self):
        e = self.make()
        e.yaw_offset = np.radians(179.0)
        e.set_vision_yaw(np.radians(-179.0), weight=1.0)  # 2 degrees away across the +-180 seam
        self.assertAlmostEqual(np.degrees(e.yaw_offset) % 360, 181.0, delta=0.01)

    def test_one_euro_filter_calms_jitter_but_follows_fast_motion(self):
        rng = np.random.default_rng(1)
        f = OneEuroFilter(1.0, 0.007)
        t, outs = 0.0, []
        for _ in range(200):  # standing still with +-3 px noise
            t += 1 / 100
            outs.append(f(np.array([500.0, 300.0]) + rng.normal(0, 3, 2), t))
        self.assertLess(np.std([o[0] for o in outs[100:]]), 1.8)
        for i in range(30):  # then a fast sweep: the output must catch up within ~0.3 s
            t += 1 / 100
            o = f(np.array([500.0 + 40 * i, 300.0]), t)
        self.assertGreater(o[0], 500 + 40 * 29 - 150)


class MouseDriverTests(unittest.TestCase):
    def test_button_released_when_disabled(self):
        from pipeline import MouseDriver

        class FakePG:
            def __init__(self):
                self.log = []

            def mouseDown(self, **kw):
                self.log.append("down")

            def mouseUp(self, **kw):
                self.log.append("up")

            def moveTo(self, x, y, **kw):
                self.log.append(("move", x, y))

        m = MouseDriver(1920, 1080, rate_hz=500, enabled=True)
        m._pg = fake = FakePG()
        m.set_geometry(1920, 1080, (100, 50))
        m.start()
        m.set_target(5000, -20)  # off-screen target gets clamped to the display and offset by its origin
        time.sleep(0.1)
        self.assertIn(("move", 100 + 1919, 50 + 0), fake.log)
        m.button(True)
        m.button(True)
        self.assertEqual(fake.log.count("down"), 1)
        m.enabled = False  # switching control off must not leave the button stuck
        self.assertEqual(fake.log.count("up"), 1)
        m.button(True)  # ignored while disabled
        self.assertEqual(fake.log.count("down"), 1)


if __name__ == "__main__":
    unittest.main()
