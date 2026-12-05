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
    p.add_argument("--smoothing", type=float, default=0.35, help="aim smoothing 0-1 (1 = off, lower = steadier but laggier)")
    p.add_argument(
        "--no-auto-yaw",
        action="store_true",
        help="do NOT take the heading from the marker (old behaviour: only 'point at the centre + c' sets it). "
        "By default the marker is the compass: whenever it is visible the heading is derived from it.",
    )
    p.add_argument(
        "--frame-offset-ms",
        type=float,
        default=0.0,
        help="shift the IMU lookup for each video frame by this many ms (camera timestamps usually run 20-80 ms 'early' or 'late' "
        "against the sensor clock; if the position / heading wobbles while you rotate the phone, try +-40)",
    )
    p.add_argument(
        "--aim-offset",
        default=None,
        help="x,y,z metres of the point you aim from relative to the back camera, in PHONE axes (x right, y up the screen, "
        "z out of the screen). e.g. 0,0.06,0 if the camera is 6 cm below the top edge. Default: the ray starts at the camera.",
    )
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
    age = f", {st.position_age_s:.0f}s old" if st.position_age_s is not None else ""
    put_text(
        pad,
        f"distance to screen {st.distance_screen_m:.2f} m (centre {st.distance_centre_m:.2f} m){age}",
        (10, 64),
        0.5,
        (120, 255, 255),
    )
    if st.yaw_age_s is None:
        head, hcol = "heading: NOT LOCKED (show the marker to the camera)", (100, 100, 255)
    elif st.yaw_age_s < 2.0:
        head, hcol = f"heading: locked on marker, offset {st.yaw_offset_deg:+.1f} deg", (80, 220, 80)
    else:
        head, hcol = f"heading: marker not seen for {st.yaw_age_s:.0f}s (IMU holds it), offset {st.yaw_offset_deg:+.1f} deg", (80, 200, 255)
    put_text(pad, head, (10, 86), 0.5, hcol)
    if st.trim_deg != (0.0, 0.0):
        put_text(pad, f"re-centre trim: yaw {st.trim_deg[0]:+.1f}  pitch {st.trim_deg[1]:+.1f} deg", (10, 108), 0.45, (180, 180, 180))
    put_text(
        pad,
        f"mouse: {'ON' if mouse.enabled else 'off'}   [m] toggle  [c] re-centre (optional)  [x] clear trim",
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
    if args.aim_offset:
        engine.aim_origin_dev = np.array([float(v) for v in args.aim_offset.split(",")])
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

    gui = not args.no_gui
    if gui:
        cv2.namedWindow("AimLink video", cv2.WINDOW_NORMAL)
        cv2.namedWindow("AimLink aim", cv2.WINDOW_AUTOSIZE)
    else:
        print("[main] headless: vision + aiming run, no windows. Ctrl+C quits" + ("; mouse control is ON" if mouse.enabled else " (add --mouse to move the cursor)"))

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
    last_status = 0.0
    while True:
        if seen_config != state.config_version:  # phone picked another screen / marker
            seen_config = state.config_version
            if state.marker_spec is not None and state.marker_pos_h is not None:
                vision.configure(state.marker_spec, state.marker_pos_h)
            # last-resort hint for the labelling choice: the user stands near the marker (NOT at the default distance)
            mp = state.marker_pos_h or (0.0, float(engine.default_position[1]), 0.0)
            vision.prior_position_h = np.array([mp[0], mp[1], float(engine.default_position[2])])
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
                q_frame = state.sensors.orientation_at(raw.t_phone_ms + args.frame_offset_ms)
                res = vision.process(img, q_frame, raw.screen_angle, yaw_ref=engine.yaw_reference())
                last_info = res.info
                if res.phone_position is not None:
                    engine.set_phone_position(res.phone_position)
                    put_text(
                        res.annotated,
                        f"distance to screen {res.distance_screen_m:.2f} m | to marker {res.distance_marker_m:.2f} m",
                        (10, res.annotated.shape[0] - 40),
                        0.6,
                        (120, 255, 255),
                        2,
                    )
                    # heading from the marker: only trust it when gravity (IMU) and the marker agree on "up"
                    if not args.no_auto_yaw and res.yaw_offset_rad is not None and (res.tilt_residual_deg or 0.0) < 10.0:
                        engine.set_vision_yaw(res.yaw_offset_rad, tilt_deg=res.tilt_residual_deg or 0.0)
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

        if not gui:  # headless: a one-line status once per second, Ctrl+C to quit (handled below)
            if now - last_status >= 1.0:
                last_status = now
                st = engine.state
                px = f"{st.hit_px[0]:.0f},{st.hit_px[1]:.0f}px" if st.hit_px else "no aim"
                print(
                    f"[status] video {video_fps:4.1f} fps | sensors {state.sensors.rate_hz():5.1f} Hz | aim {px} | "
                    f"distance {st.distance_screen_m:.2f} m ({'fallback' if st.position_is_default else 'vision'}) | {last_info}"
                )
            continue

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
        elif key == ord("x"):
            engine.clear_trim()
        elif key == ord("m"):
            mouse.enabled = not mouse.enabled
            print(f"[mouse] {'enabled' if mouse.enabled else 'disabled'}")

    mouse.enabled = False  # releases a held button
    if gui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[main] bye")
