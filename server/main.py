#!/usr/bin/env python3
"""AimLink PC server.

    python main.py                      # serve the phone page + show the live stream
    python main.py --mouse              # also start with mouse control enabled
    python main.py --screen-w-m 1.2 --screen-h-m 0.68 --phone-pos 0,-3,-0.3

Keys in the OpenCV window:   q / ESC quit    c calibrate (aim phone at screen centre)    m toggle mouse
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from certs import ensure_cert, lan_ips
from config_store import ConfigStore
from net import start_server_thread
from calibration import Calibrator
from profiles import CameraProfiles, intrinsics_for
from pipeline import AimEngine, MouseDriver, ScreenConfig, SharedState, VisionTracker
from sensor_buffer import quat_to_matrix

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AimLink PC server")
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--dist", type=Path, default=HERE.parent / "dist", help="folder with the built phone web app")
    p.add_argument("--mouse", action="store_true", help="start with mouse control enabled")
    p.add_argument("--no-gui", action="store_true", help="headless (no OpenCV windows)")
    p.add_argument("--screen", default=None, help="screen config id (file in configs/screens/); default: last used")
    p.add_argument("--marker", default=None, help="marker config id (file in configs/markers/); default: last used")
    p.add_argument("--screen-w-m", type=float, default=None, help="override the screen config: width in metres")
    p.add_argument("--screen-h-m", type=float, default=None, help="override the screen config: height in metres")
    p.add_argument("--screen-px", default="", help="override the screen config: resolution WxH")
    p.add_argument(
        "--phone-pos",
        default=None,
        help="override the screen config: fallback phone position x,y,z in metres relative to the screen centre "
        "(x right, y away from screen is NEGATIVE, z up) - used until vision provides one",
    )
    p.add_argument("--smoothing", type=float, default=0.35, help="aim EMA factor 0-1 (1 = off)")
    return p.parse_args()


def detect_screen_px(arg: str) -> tuple[int, int]:
    if arg:
        w, h = arg.lower().split("x")
        return int(w), int(h)
    try:
        import pyautogui

        s = pyautogui.size()
        return int(s.width), int(s.height)
    except Exception:
        return 1920, 1080


def put_text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_aim_pad(engine: AimEngine, mouse: MouseDriver, size=(640, 360)) -> np.ndarray:
    w, h = size
    pad = np.full((h, w, 3), 24, np.uint8)
    cv2.rectangle(pad, (0, 0), (w - 1, h - 1), (90, 90, 90), 2)
    cv2.line(pad, (w // 2, 0), (w // 2, h), (50, 50, 50), 1)
    cv2.line(pad, (0, h // 2), (w, h // 2), (50, 50, 50), 1)
    st = engine.state
    if st.hit_px is not None:
        x = int(st.hit_px[0] / engine.screen.px_w * w)
        y = int(st.hit_px[1] / engine.screen.px_h * h)
        col = (80, 220, 80) if st.on_screen else (60, 60, 230)
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        cv2.circle(pad, (x, y), 9, col, 2)
        cv2.line(pad, (x - 16, y), (x + 16, y), col, 1)
        cv2.line(pad, (x, y - 16), (x, y + 16), col, 1)
        put_text(pad, f"{st.hit_px[0]:.0f}, {st.hit_px[1]:.0f} px", (10, h - 12))
    else:
        put_text(pad, "no aim (pointing away from screen / no data)", (10, h - 12), color=(100, 100, 255))
    p = st.phone_position
    put_text(pad, f"screen: {engine.screen.name or '-'}", (10, h - 32), 0.45, (180, 180, 180))
    put_text(
        pad,
        f"phone pos {p[0]:+.2f} {p[1]:+.2f} {p[2]:+.2f} m ({'fallback' if st.position_is_default else 'vision'})",
        (10, 20),
        0.5,
    )
    put_text(
        pad,
        f"mouse: {'ON' if mouse.enabled else 'off'}   [m] toggle  [c] calibrate",
        (10, 42),
        0.5,
        (80, 220, 80) if mouse.enabled else (180, 180, 180),
    )
    return pad


def main() -> None:
    args = parse_args()
    # built-in fallback, replaced right below by the selected configs/screens/*.json
    px_w, px_h = detect_screen_px(args.screen_px)
    screen = ScreenConfig(0.70, 0.40, px_w, px_h)
    pos = (0.0, -2.0, -0.2)

    state = SharedState()
    state.configs = ConfigStore(HERE / "configs")
    state.detect_px = lambda: detect_screen_px(args.screen_px)
    state.overrides = {
        "width_m": args.screen_w_m,
        "height_m": args.screen_h_m,
        "default_position": tuple(float(v) for v in args.phone_pos.split(",")) if args.phone_pos else None,
    }
    if args.screen_px:
        state.overrides["px_w"], state.overrides["px_h"] = detect_screen_px(args.screen_px)
    engine = AimEngine(screen, default_position=pos, smoothing=args.smoothing)
    mouse = MouseDriver(px_w, px_h, enabled=args.mouse)
    mouse.start()
    engine.mouse = mouse
    state.engine = engine
    state.profiles = CameraProfiles(HERE / "calibration")
    engine.on_calibrated = state.save_yaw
    state.calibrator = Calibrator(state)  # chessboard intrinsics calibration, driven from the phone's Calibrate screen
    vision = VisionTracker()
    try:
        state.apply_setup(args.screen, args.marker, persist=bool(args.screen or args.marker))
    except ValueError as e:
        print(f"[setup] WARNING: {e}\n[setup] using built-in defaults (0.70 x 0.40 m screen)")

    ips = lan_ips()
    ssl_ctx = ensure_cert(HERE / "certs", ips)
    start_server_thread(state, args.dist, args.host, args.port, ssl_ctx)

    print("\n" + "=" * 62)
    print(" AimLink server running. On the phone (same Wi-Fi) open:")
    for ip in ips or ["<pc-ip>"]:
        print(f"     https://{ip}:{args.port}")
    print(" Accept the certificate warning once (Advanced -> Proceed).")
    sc = engine.screen
    print(f" Screen: {sc.name or 'default'} {sc.px_w}x{sc.px_h}px = {sc.width_m} x {sc.height_m} m")
    print(f" Marker: {state.marker_spec.name if state.marker_spec else 'none'}   (pick another in the phone app)")
    print("=" * 62 + "\n")

    if args.no_gui:
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return

    cv2.namedWindow("AimLink video", cv2.WINDOW_NORMAL)
    cv2.namedWindow("AimLink aim", cv2.WINDOW_AUTOSIZE)

    waiting = np.full((480, 640, 3), 20, np.uint8)
    put_text(waiting, "Waiting for phone video...", (150, 230), 0.8)
    put_text(waiting, f"open https://{(ips or ['<pc-ip>'])[0]}:{args.port} on the phone", (110, 270), 0.55, (180, 180, 180))
    last_img = waiting

    fps_count, fps_t0, video_fps = 0, time.time(), 0.0
    last_lag = None  # (video_lag_ms)
    last_info = ""
    last_frame_ts = 0.0

    seen_profile = -1
    seen_config = -1
    while True:
        if seen_config != state.config_version:  # phone picked another screen / marker
            seen_config = state.config_version
            if state.marker_spec is not None and state.marker_pos_h is not None:
                vision.configure(state.marker_spec, state.marker_pos_h)
        if seen_profile != state.profile_version:  # camera changed / profile saved -> hand intrinsics to the tracker
            seen_profile = state.profile_version
            cam = state.camera or {}
            vision.CAMERA_MATRIX, vision.DIST_COEFFS = intrinsics_for(state.profile, int(cam.get("w") or 0), int(cam.get("h") or 0))
        state.frame_event.wait(0.01)
        raw = state.take_frame()
        if raw is not None:
            img = cv2.imdecode(np.frombuffer(raw.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                # orientation exactly at the instant this frame was captured (phone clock -> phone clock)
                q_frame = state.sensors.orientation_at(raw.t_phone_ms)
                res = vision.process(img, q_frame)
                last_info = res.info
                if res.phone_position is not None:
                    engine.set_phone_position(res.phone_position)
                last_img = res.annotated

                off = state.sensors.clock_offset_ms()
                if off is not None:
                    last_lag = (raw.recv_ms - raw.t_phone_ms) - off
                last_frame_ts = time.time()
                fps_count += 1

                if q_frame is not None:  # overlay the camera's forward axis orientation
                    R = quat_to_matrix(q_frame)
                    d = R @ np.array([0, 0, -1.0])
                    heading = (np.degrees(np.arctan2(d[0], d[1])) + 360) % 360
                    elev = np.degrees(np.arcsin(np.clip(d[2], -1, 1)))
                    put_text(last_img, f"heading {heading:6.1f}  elev {elev:6.1f}  (at capture)", (10, 44), 0.5, (255, 220, 120))

        now = time.time()
        if now - fps_t0 >= 1.0:
            video_fps = fps_count / (now - fps_t0)
            fps_count, fps_t0 = 0, now

        view = last_img.copy()
        if now - last_frame_ts > 1.5 and last_img is not waiting:
            put_text(view, "VIDEO STALLED", (10, view.shape[0] - 14), 0.7, (60, 60, 255), 2)
        lag_txt = f"{last_lag:.0f} ms" if last_lag is not None else "?"
        put_text(
            view,
            f"video {video_fps:4.1f} fps | lag {lag_txt} | sensors {state.sensors.rate_hz():5.1f} Hz "
            f"[{state.sensors.source}] | cam {state.camera_key or '?'} | {last_info}",
            (10, 20),
            0.5,
            (120, 255, 120) if state.sensor_connected else (100, 100, 255),
        )
        cv2.imshow("AimLink video", view)
        cv2.imshow("AimLink aim", draw_aim_pad(engine, mouse))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            engine.calibrate()
        elif key == ord("m"):
            mouse.enabled = not mouse.enabled
            print(f"[mouse] {'enabled' if mouse.enabled else 'disabled'}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
