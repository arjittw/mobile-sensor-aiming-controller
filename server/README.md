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

### Run with Docker Compose

With Docker Desktop (or Docker Engine with the Compose plugin) installed, run this from the project root:

```bash
docker compose up --build
```

Open `https://<computer-LAN-IP>:8443` on the phone while it is on the same Wi-Fi, then accept the self-signed
certificate warning. The server may print a Docker-internal IP; use the computer's LAN IP instead. The container
keeps certificates, setup choices and camera calibrations in `server/certs/`, `server/configs/` and
`server/calibration/` on the host. Stop it with `Ctrl+C` (or `docker compose down`).

The container runs headless: it serves the phone app and processes camera/video, but cannot show OpenCV windows
or move the host computer's mouse. For mouse control and the live desktop windows, use the local Python setup below.

### Run locally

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
| `c` | optional re-centre – hold the phone pointing at the exact centre of the screen first (or tap **Re-centre** on the phone). With the marker locked this only trims how you hold the phone; it re-sets the heading only if that is clearly wrong (> 30°) or the marker was never seen |
| `x` | clear that trim |
| `m` | toggle real mouse control (off by default; or start with `--mouse`; can also be toggled with the phone's **Mouse ON/OFF** button while streaming) |
| `q` / Esc | quit |

The phone's **FIRE** button sends mouse down/up (when mouse control is on).
When mouse control is on, the phone touchpad switches to zones: left edge = right-click, centre = left-click, right edge drag = scroll, and the bottom 20% is a text field that sends typed text to the currently focused PC app. Tap the text field to open the phone keyboard. Turn mouse control off to restore the usual stick/game routing.

### Useful options
```
python main.py --screen-w-m 1.2 --screen-h-m 0.68      # physical size of your screen's active area
python main.py --phone-pos 0,-3,-0.3                   # fallback standing position until vision works
python main.py --screen-px 2560x1440                   # override auto-detected resolution
python main.py --smoothing 0.2                         # steadier cursor (1 = off)
python main.py --mouse                                 # start with the mouse on (heading comes from the marker by default)
python main.py --no-auto-yaw                           # old behaviour: heading only from the re-centre button
python main.py --aim-offset 0,0.06,0                   # aim point relative to the back camera (phone axes, metres)
python main.py --frame-offset-ms 40                    # shift IMU<->video sync if position wobbles while you rotate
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

## `/game` - 2D arcade shooter + touchpad

The phone still controls the mouse exactly as before. If you *also* open **`https://<pc-ip>:8443/game`** (served by the same
Python process, no build step - `server/game/index.html`) the page connects to `/ws/game` and gets the aim, FIRE and touchpad
events too.

* **Aim** - reticle follows where the phone points (same aim as the mouse), **FIRE** shoots whatever is under it.
* **Move** - the spaceship flies around the whole screen with the phone's **touchpad** (below the FIRE button). Rocks fly out of the
  vanishing point (`scale = F / (F + z)`) and land in a lane; if one reaches you while you are in it, you lose a life. **Tap** the pad = dash (brief invulnerability).
* Without a phone the game falls back to mouse (aim/click), arrows/WASD (move), Space (fire), Shift (dash).

**Touchpad** (phone, `src/components/TouchPad.tsx`): floating thumbstick. Tap, drag, and stick vector are all sent on `/ws/sensors`:
`{"k":"pad","e":"down|move|up|tap","x":-1..1,"y":-1..1,"dx":px,"dy":px}`.

| `/game` open? | touchpad does |
|---|---|
| no (mouse mode) | holds the **arrow keys** (stick past 35 % = key down; works while mouse control is on, `m`) |
| yes | steers the spaceship; arrow keys are *not* pressed |

The server releases held arrow keys on pad-up, phone disconnect, mouse-off, or if the phone goes silent for 0.8 s.
Game protocol (server -> game, `/ws/game`): `hello`, `phone`, `aim {x,y,on}` (fractions of the screen), `fire {down}`, `pad {...}`. See `server/game_hub.py`.
Test without hardware: `python tests/game_sim.py`.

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
   reprojection error **and** by gravity (weight 1 px/deg): the IMU orientation at the capture instant
   (`orientation_at(frame.t)`) must agree with "marker up = world up". A frame whose pose disagrees with gravity by
   more than 20 deg is dropped.
   A symmetric chessboard (7x7 corners looks identical turned by 90 deg, any board by 180 deg) produces several equally
   good labellings that differ only by a rotation about the board centre. They are told apart by the **heading** they imply:
   (a) the engine's locked heading offset (continuity, kept alive by the IMU) if known, else (b) "the phone's top edge points
   from where it stands towards the screen", else (c) nearest to the last position. (The old rule "nearest to the default
   position" was a coin flip whenever the board was nearer the screen than the default standing distance, and then stayed
   wrong - that was the random glitching of the distance readout.)
3. Invert the pose -> camera in the marker frame -> `MARKER_POSITION_H` / `rotation_deg` -> **phone position in the H-frame**.
   `distance to screen = -y`, `distance to marker = |p - marker|` (both drawn on the video and the aim pad).
4. Gates: marker too small (<18 px), reprojection error too big, gravity mismatch, and "teleport" rejection (a step longer
   than 0.35 m + 2.5 m/s x dt is only believed after 5 frames that agree with *each other*). Accepted fixes are low-passed
   in `AimEngine.set_phone_position`.

Accuracy needs the lens intrinsics (**Calibrate camera** tab). Without them a guessed focal length is used and the overlay says
`[K guessed]` - distances are then off by up to ~15 %. With real intrinsics the offline tests recover the position within ~1 cm.

**Aiming - `AimEngine`**
`position (vision) + direction (IMU, every sample)` -> ray along the phone's +Y -> intersect the screen plane `Y = 0` -> metres -> pixels.
* **1-euro filter** instead of a fixed EMA: no jitter while holding still, no lag while sweeping (`--smoothing` tunes it).
* The last vision fix is kept while the marker is out of view (`position_age_s` shows how old it is).
* **Heading comes from the marker - no calibration needed.** Each frame the marker pose gives the phone's heading in the screen frame;
  compared with the IMU (least-squares over the three device axes) it yields the ENU->screen offset. First sample snaps, later ones
  are blended (8 %, less when gravity and marker disagree), lone outliers are ignored, and when the marker is out of view the
  IMU carries the heading. So walking around / a disturbed compass / gyro drift are corrected whenever the marker is visible.
  A heading stored in the camera profile is only a starting guess.
* **Re-centre (optional, `c`)**: removes the small bias of how *you* hold the phone (yaw + pitch trim, not stored). If the error is
  big (> 30 deg) or the marker was never seen, it re-sets the heading instead (the old behaviour).
* `--aim-offset x,y,z`: the ray starts at the camera by default; give the offset of the point you really aim from (phone axes)
  to model the lever arm when you tilt the phone.

**Mouse - `MouseDriver`**
120 Hz thread, cursor clamped to the target display (+ `origin_px` for second monitors). FIRE = button down/up. The button is
released when you toggle mouse control off (`m`), quit, or the phone disconnects - it can never stay stuck.
`--no-gui` now runs the whole pipeline (vision, aiming, mouse) headless and prints a status line per second.

### Tests (no phone / screen needed)
```bash
cd server && python -m unittest discover -s tests -v
python tests/stress_sim.py new     # walking user above the real 7x7 board, pixel + IMU noise: how often is the fix wrong?
python tests/aim_e2e_sim.py        # position + vision heading + IMU -> aim point vs the true ray (no manual calibrate)
```
Renders a marker as a camera at a known pose sees it and checks position, distance, heading-from-IMU, wrong-id rejection,
teleport rejection, aim geometry, the 1-euro filter and the mouse driver (with a fake `pyautogui`).

Assumptions: back camera of a phone held in portrait (the browser delivers upright frames), marker flat on the floor, screen vertical.
The gravity/heading checks are skipped for landscape streams (`screen_angle != 0`); position still works.

## Tips
* **Orientation source** on the phone: *Relative* (gyro + accelerometer, **no magnetometer**) is the default and the right
  choice now: the marker supplies the heading, and indoors the compass is disturbed by monitors / speakers / rebar and
  changes from place to place. *Absolute* still works (the marker corrects its offset), it just gains nothing.
* Lower the resolution / JPEG quality if the lag readout grows; 640×480 @ 60 % is enough for a floor marker nearby.
* Sensor rate shown on the phone should match the chosen Hz; if it is far lower, Chrome is throttling –
  keep the screen on and the tab in the foreground (the app requests a wake lock).
* Developing the UI: `npm run dev` serves plain HTTP, which phones block for sensors/camera, so use the build served by Python.
