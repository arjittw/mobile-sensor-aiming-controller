# AimLink – phone as a handheld aiming controller

```
 PHONE (Chrome, Android)                              PC (Python)
 ┌──────────────────────────┐   wss /ws/sensors      ┌────────────────────────────┐
 │ AbsoluteOrientationSensor│ ─── 60-200 Hz JSON ──▶ │ SensorBuffer (timeline)    │
 │ devicemotion (gyro/accel)│   (own TCP connection) │         │                  │
 │ FIRE / CALIBRATE buttons │                        │         ▼                  │
 │                          │                        │ AimEngine ──▶ MouseDriver  │
 │ Camera ─▶ Web Worker     │   wss /ws/video        │    ▲                       │
 │   JPEG encode            │ ─── JPEG + timestamp ─▶│ VisionTracker (ArUco)      │
 │   (own TCP connection)   │                        │ OpenCV window (live view)  │
 └──────────────────────────┘                        └────────────────────────────┘
```

## Python server or a separate Node.js server?

**Python only.** The data has to end up in Python anyway (OpenCV, NumPy, mouse control), so a Node
relay would add a second process, a second language and an extra hop (Node → Python over a socket or
pipe) for both the video and the sensor data – more latency, nothing gained. `aiohttp` handles HTTPS and
WebSockets fine, and it also serves the phone web app itself, so you only run one thing.

## Why the video lag does not affect the aim

1. **Two separate connections.** Sensors and video are different WebSockets (different TCP streams, different
   coroutines on the server, and on the phone the video is encoded in a Web Worker). A big JPEG can't block an orientation sample.
2. **Never queue stale data.** The phone drops video frames when the socket backlog grows (`bufferedAmount`),
   and the PC GUI always takes only the newest frame.
3. **One shared clock.** Every orientation sample *and* every video frame is stamped with the phone's own
   capture time (epoch ms). When a frame arrives 150 ms late, `SensorBuffer.orientation_at(frame.t)` slerps the
   orientation *at the exact moment that frame was captured*. That's what you need for the ArUco/PnP step.
4. **Aiming does not wait for vision.** `AimEngine.on_orientation()` runs for every sensor sample using the
   latest known phone position. Vision only refreshes the *position* (which changes slowly) whenever a frame is processed.
   The mouse is driven by its own 120 Hz thread.

The video window shows the measured lag (`recv - capture - clock offset`).

## Setup

```bash
# 1. build the phone web app (project root)
npm install
npm run build            # -> dist/index.html (single file)

# 2. start the PC server
cd server
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The console prints something like `https://192.168.1.23:8443`. Open it **in Chrome on the phone** (same Wi-Fi),
accept the certificate warning once (*Advanced → Proceed*), tap **Connect & start streaming**.

Why HTTPS? Browsers only expose camera + motion sensors on secure origins. The server creates a self-signed
certificate for your LAN IP on first run (`server/certs/`, re-created automatically if your IP changes).

Windows: allow Python through the firewall for private networks the first time it asks (port 8443).

### Screen + marker configs
Your physical setup (monitor / TV size, ArUco / chessboard sizes and where they lie) is stored as JSON in
`server/configs/screens/` and `server/configs/markers/` - see `configs/README.md` for every field.
Pick the active pair in the phone app (**Setup** card, before *Connect*), or start with
`python main.py --screen tv --marker aruco_40cm_tv`. The last choice is remembered in `configs/active.json`.
Edit or add files while the server runs and tap *Refresh* on the phone. `--screen-w-m / --screen-h-m / --screen-px / --phone-pos`
still work as one-off overrides of the selected screen.

### Keys in the OpenCV window
| key | action |
|-----|--------|
| `c` | calibrate – hold the phone pointing at the exact centre of the screen first (or tap **Calibrate** on the phone) |
| `m` | toggle real mouse control (off by default; or start with `--mouse`) |
| `q` / Esc | quit |

The phone's **FIRE** button sends mouse down/up (when mouse control is on).

### Useful options
```
python main.py --screen-w-m 1.2 --screen-h-m 0.68      # physical size of your screen's active area
python main.py --phone-pos 0,-3,-0.3                   # fallback standing position until vision works
python main.py --screen-px 2560x1440                   # override auto-detected resolution
python main.py --smoothing 0.2                         # steadier cursor (1 = off)
python main.py --auto-yaw --mouse                      # heading from the marker, start with the mouse on
python main.py --no-gui                                # headless
```

## Camera calibration (intrinsics) - "Calibrate camera" tab
`solvePnP` needs the lens intrinsics of the camera you stream with. The phone app has a **Calibrate camera** tab for that:

1. Pick the **chessboard** (any `type: "chessboard"` file in `configs/markers/` - inner corners + square size come from it),
   scan and pick the **camera** (and 0.5x zoom if you use the ultra-wide) and the **resolution** you will stream at.
   The screen shows which file that camera uses: `server/calibration/<camera-key>.json` (key = camera name + zoom) and
   whether it already holds a calibration.
2. Tap **Start calibration** and hover the phone over the board, moving slowly and tilting it. The PC (OpenCV) takes the photos by itself:
   a frame is only kept if the whole board is found, it is big enough, well exposed, **sharp** (edge sharpness relative to the recent best frames),
   **steady** (corners barely moved between frames) and **different** from every earlier shot. Everything else is skipped (counted on screen).
   Live hints say where to move the board / when to tilt more.
3. After ~30 shots (or **Finish now**, min. 12) `cv2.calibrateCamera` runs, views with outlier reprojection error are dropped and the model is re-fitted,
   and `camera_matrix`, `dist_coeffs` and a `calibration` block (rms, views, image size, date, board) are written into **that camera's** profile file.
   Poor results (RMS too high / implausible focal length) are *not* saved. The running aim loop picks up the new intrinsics immediately.

Intrinsics belong to a resolution: they are rescaled automatically for the same aspect ratio, ignored for another one (re-calibrate then).
Code: `server/calibration.py` (all thresholds in `Tuning`), API `GET /api/calibration/status`, `POST .../start|finish|cancel`, UI `src/components/CalibrationScreen.tsx`.

## Protocol

**`/ws/sensors`** (text JSON, phone → PC). `t` = phone epoch ms (float).
```
{"k":"hello","ua":"...","screen":{...}}
{"k":"o","s":123,"t":1.7e12,"q":[x,y,z,w],"src":"AbsoluteOrientationSensor"}    # device->earth quaternion
{"k":"m","t":...,"rr":[beta,gamma,alpha] deg/s,"acc":[x,y,z],"ag":[x,y,z],"dt":0.016}
{"k":"btn","name":"fire"|"calibrate","down":true}
{"k":"ping","t":...}   ->   PC replies {"k":"pong","t":<same>,"s":<server ms>}
```
**`/ws/video`** (binary, phone → PC): `[uint32 BE header_len][header JSON][JPEG]`,
header = `{"id":n,"t":capture_epoch_ms,"w":640,"h":480,"a":screen_angle}`.

Quaternion convention: W3C Generic Sensor `AbsoluteOrientationSensor` – rotation of the device frame
(x right, y up the screen, z out of the screen) into the earth frame (x East, y North, z Up). If the
`DeviceOrientation` fallback is used the phone converts its Euler angles to the same quaternion.
The phone's aim axis is the device **−Z** (out of the back, same as the camera).

## Distance, aiming and mouse (`server/pipeline.py`)

**Finding the distance - `VisionTracker`** (floor marker of known size at a known place)
1. ArUco (or chessboard, `findChessboardCornersSB`) corners in the frame, sub-pixel refined.
2. `cv2.solvePnPGeneric` with IPPE (planar target -> two candidate poses). The wrong one of the pair is rejected by
   reprojection error **and** by gravity: the IMU orientation at the capture instant (`orientation_at(frame.t)`) must agree
   with "marker up = world up". A symmetric chessboard (7x7 corners looks identical turned by 90 deg) produces several
   labellings; the one nearest the last / expected standing position wins - an ArUco marker has no such ambiguity.
3. Invert the pose -> camera in the marker frame -> `MARKER_POSITION_H` / `rotation_deg` -> **phone position in the H-frame**.
   `distance to screen = -y`, `distance to marker = |p - marker|` (both drawn on the video and the aim pad).
4. Gates: marker too small (<18 px), reprojection error too big, and "teleport" rejection (a fix >1 m from the last one
   must be seen 5 frames in a row). Accepted fixes are low-passed in `AimEngine.set_phone_position`.

Accuracy needs the lens intrinsics (**Calibrate camera** tab). Without them a guessed focal length is used and the overlay says
`[K guessed]` - distances are then off by up to ~15 %. With real intrinsics the offline tests recover the position within ~1 cm.

**Aiming - `AimEngine`**
`position (vision) + direction (IMU, every sample)` -> ray along the phone's +Y -> intersect the screen plane `Y = 0` -> metres -> pixels.
* **1-euro filter** instead of a fixed EMA: no jitter while holding still, no lag while sweeping (`--smoothing` tunes it).
* The last vision fix is kept while the marker is out of view (`position_age_s` shows how old it is).
* Heading calibration: `c` / **Calibrate** (point at the screen centre), **or** `--auto-yaw`: the camera pose from the marker
  gives the world heading directly (`VisionResult.yaw_offset_rad`), which also cancels gyro drift of the *Relative* source.
  It is only applied while the marker's "up" and the IMU's gravity agree within 12 deg.

**Mouse - `MouseDriver`**
120 Hz thread, cursor clamped to the target display (+ `origin_px` for second monitors). FIRE = button down/up. The button is
released when you toggle mouse control off (`m`), quit, or the phone disconnects - it can never stay stuck.
`--no-gui` now runs the whole pipeline (vision, aiming, mouse) headless and prints a status line per second.

### Tests (no phone / screen needed)
```bash
cd server && python -m unittest discover -s tests -v
```
Renders a marker as a camera at a known pose sees it and checks position, distance, heading-from-IMU, wrong-id rejection,
teleport rejection, aim geometry, the 1-euro filter and the mouse driver (with a fake `pyautogui`).

Assumptions: back camera of a phone held in portrait (the browser delivers upright frames), marker flat on the floor, screen vertical.
The gravity/heading checks are skipped for landscape streams (`screen_angle != 0`); position still works.

## Tips
* **Orientation source** on the phone: *Absolute* uses the magnetometer (stable heading, but indoors it can drift near
  metal/monitors); *Relative* is gyro-only (smooth, drifts slowly – re-calibrate with the button). Try both.
  Because the aim is calibrated once against the screen, *Relative* is often the better choice for pointing.
* Lower the resolution / JPEG quality if the lag readout grows; 640×480 @ 60 % is enough for a floor marker nearby.
* Sensor rate shown on the phone should match the chosen Hz; if it is far lower, Chrome is throttling –
  keep the screen on and the tab in the foreground (the app requests a wake lock).
* Developing the UI: `npm run dev` serves plain HTTP, which phones block for sensors/camera, so use the build served by Python.
