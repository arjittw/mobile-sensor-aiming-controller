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

    # ---- symmetric chessboard: the labelling must come from the HEADING, not from "nearest to the default position"
    def _chess_setup(self):
        marker = np.array([0.0, -0.845, -1.04])  # the user's real board: 7x7 corners, 4.25 cm squares, 0.845 m from the screen
        self.tracker.configure(marker_spec("chessboard", inner_corners=(7, 7), square_size_m=0.0425), tuple(marker))
        self.tracker.prior_position_h = np.array([0.0, -2.0, -0.2])  # monitor.json default: 2 m away = far from the truth
        canvas, corners = chess_canvas(7, 7, 0.0425)
        return marker, canvas, corners

    def test_chessboard_near_screen_no_wrong_labelling(self):
        marker, canvas, corners = self._chess_setup()
        for dx, dy in [(0.1, 0.1), (0.2, -0.15), (-0.2, 0.15), (-0.15, -0.1), (0.05, 0.0)]:
            pos = marker + np.array([dx, dy, 0.84])
            R = look_down_camera(pos, pos + np.array([0.0, 0.0, -0.8]), roll_deg=15)  # top edge towards the screen
            frame = render_plane(corners, canvas, marker, 0.0, pos, R)
            self.tracker._last_pos = None
            res = self.tracker.process(frame, matrix_to_quat(rot_z(-np.radians(40)) @ R @ CAM_FROM_DEVICE))
            self.assertIsNotNone(res.phone_position, res.info)
            self.assertLess(float(np.linalg.norm(res.phone_position - pos)), 0.03, f"offset {dx, dy}: {res.info}")
            self.assertAlmostEqual(res.distance_screen_m, -pos[1], delta=0.03)

    def test_chessboard_known_heading_beats_aim_prior(self):
        """Phone turned 80 deg away from the screen (so 'aiming at the screen' would pick the wrong labelling): the engine's
        locked heading offset still gets it right."""
        marker, canvas, corners = self._chess_setup()
        pos = marker + np.array([0.15, 0.1, 0.84])
        R = look_down_camera(pos, pos + np.array([0.0, 0.0, -0.8]), roll_deg=80)
        frame = render_plane(corners, canvas, marker, 0.0, pos, R)
        yaw = np.radians(-25.0)
        q = matrix_to_quat(rot_z(-yaw) @ R @ CAM_FROM_DEVICE)
        res = self.tracker.process(frame, q, 0, yaw_ref=yaw + np.radians(8))  # reference only has to be within 45 deg
        self.assertIsNotNone(res.phone_position, res.info)
        self.assertLess(float(np.linalg.norm(res.phone_position - pos)), 0.03, res.info)
        self.assertAlmostEqual(res.yaw_offset_rad, yaw, delta=np.radians(1.0))

    def test_gravity_disagreement_rejects_the_frame(self):
        size = 0.4
        self.tracker.configure(marker_spec("aruco", marker_size_m=size, marker_id=0), tuple(self.marker_h))
        canvas, corners = aruco_canvas(size)
        pos = np.array([0.1, -3.0, -0.2])
        R = look_down_camera(pos, self.marker_h)
        frame = render_plane(corners, canvas, self.marker_h, 0.0, pos, R)
        tilted = matrix_to_quat(rot_z(0.3) @ R @ CAM_FROM_DEVICE @ np.array([[1, 0, 0], [0, np.cos(0.8), -np.sin(0.8)], [0, np.sin(0.8), np.cos(0.8)]]))
        res = self.tracker.process(frame, tilted)
        self.assertIsNone(res.phone_position)
        self.assertIn("gravity", res.info)

    def test_inconsistent_jumps_are_never_confirmed(self):
        size = 0.4
        self.tracker.configure(marker_spec("aruco", marker_size_m=size, marker_id=0), tuple(self.marker_h))
        canvas, corners = aruco_canvas(size)
        mk = lambda p: render_plane(corners, canvas, self.marker_h, 0.0, np.array(p), look_down_camera(np.array(p), self.marker_h))
        self.assertIsNotNone(self.tracker.process(mk([0.0, -3.0, -0.2]), None).phone_position)
        spots = [mk([2.0, -3.5, -0.2]), mk([-2.0, -3.5, -0.2]), mk([0.0, -5.0, -0.2])]  # three different wrong places, 3 x 3 frames
        for i in range(9):
            self.assertIsNone(self.tracker.process(spots[i % 3], None).phone_position, f"frame {i}")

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
        e.set_vision_yaw(np.radians(179.0))  # first sample snaps (no heading known yet)
        self.assertAlmostEqual(np.degrees(e.yaw_offset), 179.0, delta=0.01)
        e.set_vision_yaw(np.radians(-179.0), weight=1.0)  # 2 degrees away across the +-180 seam
        self.assertAlmostEqual(np.degrees(e.yaw_offset) % 360, 181.0, delta=0.01)

    def test_vision_yaw_ignores_lone_outliers_but_follows_a_real_change(self):
        e = self.make()
        e.set_vision_yaw(np.radians(10.0))
        e.set_vision_yaw(np.radians(100.0))  # one bad frame (labelling flip, bad pose)
        self.assertAlmostEqual(np.degrees(e.yaw_offset), 10.0, delta=0.01)
        for _ in range(e.YAW_OUTLIER_CONFIRM):  # ... but a consistent new heading (IMU re-initialised) is accepted
            e.set_vision_yaw(np.radians(100.0))
        self.assertAlmostEqual(np.degrees(e.yaw_offset), 100.0, delta=0.01)

    def test_yaw_reference_expires(self):
        e = self.make()
        self.assertIsNone(e.yaw_reference())
        e.set_vision_yaw(np.radians(20.0))
        self.assertAlmostEqual(e.yaw_reference(), np.radians(20.0))
        e._yaw_ref_time -= e.YAW_STALE_S + 1
        self.assertIsNone(e.yaw_reference())
        e.set_vision_yaw(np.radians(50.0))  # stale -> snaps instead of blending
        self.assertAlmostEqual(np.degrees(e.yaw_offset), 50.0, delta=0.01)

    def test_stored_profile_yaw_is_only_a_starting_guess(self):
        e = self.make()
        e.set_yaw_offset_deg(33.0)
        self.assertIsNone(e.yaw_reference())  # not trusted for the labelling choice
        e.set_vision_yaw(np.radians(-120.0))  # first marker sighting replaces it at once
        self.assertAlmostEqual(np.degrees(e.yaw_offset), -120.0, delta=0.01)

    def test_calibrate_with_marker_heading_is_only_a_trim(self):
        e = self.make()
        e.set_vision_yaw(np.radians(-70.0))  # marker says: ENU -> H is -70 deg
        q_here = self.quat_pointing(165, 0)  # IMU heading 165 -> H heading 165 - 70 = 95: aims 5 deg left of the centre (90)
        e.on_orientation(q_here)
        yaw_before = e.yaw_offset
        e.calibrate()
        self.assertAlmostEqual(e.yaw_offset, yaw_before)  # heading untouched
        self.assertGreater(abs(e.trim_yaw), 0.0)
        e.on_orientation(q_here)
        self.assertAlmostEqual(e.state.hit_px[0], 1000, delta=2)  # but the cursor is now centred
        e.set_vision_yaw(np.radians(-70.0))  # the marker does not wipe the trim
        e.on_orientation(q_here)
        self.assertAlmostEqual(e.state.hit_px[0], 1000, delta=2)

    def test_calibrate_with_wrong_heading_relocks_it(self):
        e = self.make()
        e.set_vision_yaw(np.radians(0.0))
        q = self.quat_pointing(20, 0)  # H heading 20 deg but we aim at the centre (90 deg): heading is 70 deg wrong
        e.on_orientation(q)
        e.calibrate()
        e.on_orientation(q)
        self.assertAlmostEqual(e.state.hit_px[0], 1000, delta=2)
        self.assertAlmostEqual(np.degrees(e.yaw_offset), 70.0, delta=0.5)
        self.assertEqual(e.trim_yaw, 0.0)

    def test_aim_origin_lever_arm(self):
        e = self.make(pos=(0.0, -2.0, 0.0))
        e.aim_origin_dev = np.array([0.0, 0.0, 0.1])  # aim point 10 cm out of the screen side of the camera
        q = self.quat_pointing(90, 0)  # device +Z (out of the screen) then points DOWN-ish/sideways -> origin shifts
        e.on_orientation(q)
        self.assertNotAlmostEqual(e.state.hit_m[1], 0.0, places=3)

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
                self.log.append("down" if kw.get("button", "left") == "left" else ("down", kw["button"]))

            def mouseUp(self, **kw):
                self.log.append("up" if kw.get("button", "left") == "left" else ("up", kw["button"]))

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

    def test_touchpad_mouse_actions(self):
        from pipeline import MouseDriver

        class FakePG:
            def __init__(self):
                self.log = []

            def mouseDown(self, **kw):
                self.log.append(("down", kw.get("button", "left")))

            def mouseUp(self, **kw):
                self.log.append(("up", kw.get("button", "left")))

            def scroll(self, clicks, **kw):
                self.log.append(("scroll", clicks))

            def write(self, text, **kw):
                self.log.append(("write", text))

            def press(self, key, **kw):
                self.log.append(("press", key, kw.get("presses", 1)))

        m = MouseDriver(1920, 1080, enabled=True)
        m._pg = fake = FakePG()
        m.button(True, "right")
        m.button(False, "right")
        m.scroll(-24)
        m.type_text("hello")
        m.press_backspace(2)
        m.enabled = False
        m.button(True, "right")
        m.scroll(24)
        m.type_text("ignored")
        m.press_backspace(1)

        self.assertIn(("down", "right"), fake.log)
        self.assertIn(("up", "right"), fake.log)
        self.assertEqual(sum(entry[1] for entry in fake.log if entry[0] == "scroll"), 100)
        self.assertIn(("write", "hello"), fake.log)
        self.assertIn(("press", "backspace", 2), fake.log)
        self.assertEqual(fake.log.count(("down", "right")), 1)
        self.assertEqual(fake.log.count(("write", "ignored")), 0)


if __name__ == "__main__":
    unittest.main()
