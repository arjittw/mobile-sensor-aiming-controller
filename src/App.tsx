import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PhoneModel from "./components/PhoneModel";
import SetupPicker from "./components/SetupPicker";
import CalibrationScreen from "./components/CalibrationScreen";
import TouchPad from "./components/TouchPad";
import { SensorStreamer, type Quat, type SensorSource, type SensorStats } from "./lib/sensors";
import { RESOLUTIONS, VideoStreamer, emptyVideoStats, listCameras, type CameraInfo, type VideoStats } from "./lib/video";

function defaultServer() {
  if (typeof location !== "undefined" && location.host && location.protocol === "https:") return location.host;
  return "192.168.1.100:8443";
}

function aimFromQuat([x, y, z, w]: Quat) {
  // direction the TOP EDGE of the phone points at (device +Y), in earth frame (E, N, U)
  const dx = 2 * (x * y - z * w);
  const dy = 1 - 2 * (x * x + z * z);
  const dz = 2 * (y * z + x * w);
  let heading = (Math.atan2(dx, dy) * 180) / Math.PI;
  if (heading < 0) heading += 360;
  const elev = (Math.asin(Math.max(-1, Math.min(1, dz))) * 180) / Math.PI;
  return { heading, elev };
}

const stateColor: Record<string, string> = {
  open: "bg-emerald-400",
  connecting: "bg-amber-400 animate-pulse",
  closed: "bg-rose-500",
  error: "bg-rose-500",
  idle: "bg-zinc-600",
};

function Dot({ state }: { state: string }) {
  return <span className={`inline-block h-2 w-2 rounded-full ${stateColor[state] ?? "bg-zinc-600"}`} />;
}

function Stat({ label, value, unit, warn }: { label: string; value: string | number; unit?: string; warn?: boolean }) {
  return (
    <div className="rounded-xl bg-zinc-900 p-2.5 ring-1 ring-zinc-800">
      <div className="text-[10px] uppercase tracking-wider text-zinc-500">{label}</div>
      <div className={`mt-0.5 font-mono text-lg leading-none ${warn ? "text-amber-300" : "text-zinc-100"}`}>
        {value}
        {unit && <span className="ml-0.5 text-[10px] text-zinc-500">{unit}</span>}
      </div>
    </div>
  );
}

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-zinc-400">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-[11px] text-zinc-600">{hint}</span>}
    </label>
  );
}

const inputCls =
  "w-full rounded-lg bg-zinc-900 px-3 py-2.5 text-sm text-zinc-100 ring-1 ring-zinc-800 outline-none focus:ring-emerald-500";

export default function App() {
  const sensors = useRef(new SensorStreamer());
  const video = useRef(new VideoStreamer());
  const videoEl = useRef<HTMLVideoElement>(null);
  const wakeLock = useRef<any>(null);

  const [tab, setTab] = useState<"aim" | "calibrate">("aim");
  const [calActive, setCalActive] = useState(false); // a calibration session owns the camera
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // settings
  const [server, setServer] = useState(defaultServer);
  const [source, setSource] = useState<SensorSource>("rel");
  const [hz, setHz] = useState(60);
  const [motion, setMotion] = useState(true);
  const [sendVideo, setSendVideo] = useState(true);
  const facing = "environment" as const; // default lens; use "Scan all cameras" -> Device to pick another
  const [cams, setCams] = useState<CameraInfo[]>([]);
  const [camId, setCamId] = useState(""); // "" = just use facing
  const [zoom, setZoom] = useState(1);
  const [scanning, setScanning] = useState(false);
  const [resIdx, setResIdx] = useState(0);
  const [fps, setFps] = useState(30);
  const [quality, setQuality] = useState(0.6);
  const [showPreview, setShowPreview] = useState(true);

  // live readouts (polled, so we do not re-render at sensor rate)
  const [sStats, setSStats] = useState<SensorStats>(sensors.current.stats);
  const [vStats, setVStats] = useState<VideoStats>(emptyVideoStats);
  const [aim, setAim] = useState({ heading: 0, elev: 0 });
  const [firing, setFiring] = useState(false);
  const [gameOpen, setGameOpen] = useState(false); // is /game open on the PC? (touchpad then steers the spaceship)
  const [mouseAvailable, setMouseAvailable] = useState(false);
  const [mouseEnabled, setMouseEnabled] = useState(false);

  const secure = typeof window !== "undefined" && window.isSecureContext;
  useEffect(() => {
    const sc = sensors.current;
    sc.onServerMsg = (m) => {
      if (m.k === "mode") setGameOpen(!!m.game);
      if (m.k === "mouse") {
        setMouseAvailable(!!m.available);
        setMouseEnabled(!!m.enabled);
      }
    };
    return () => {
      sc.onServerMsg = null;
    };
  }, []);

  const getQuat = useCallback(() => sensors.current.latestQ, []);

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      setSStats({ ...sensors.current.stats });
      setVStats({ ...video.current.stats });
      setAim(aimFromQuat(sensors.current.latestQ));
    }, 250);
    return () => clearInterval(id);
  }, [running]);

  const base = useMemo(() => `wss://${server.trim().replace(/^(wss?|https?):\/\//, "").replace(/\/$/, "")}`, [server]);

  const start = async () => {
    setError(null);
    setBusy(true);
    try {
      // sensors first: iOS needs the permission prompt inside the tap handler
      await sensors.current.start(`${base}/ws/sensors`, { source, hz, motion });
      if (sendVideo) {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Camera needs HTTPS. Open the page from the Python server (https://<pc-ip>:8443).");
        }
        const r = RESOLUTIONS[resIdx];
        await video.current.start(
          `${base}/ws/video`,
          { facing, deviceId: camId || undefined, zoom: zoom !== 1 ? zoom : undefined, width: r.w, height: r.h, fps, quality },
          videoEl.current!
        );
      }
      try {
        wakeLock.current = await (navigator as any).wakeLock?.request("screen");
      } catch { /* optional */ }
      setRunning(true);
    } catch (e: any) {
      setError(e?.message ?? String(e));
      sensors.current.stop();
      video.current.stop();
    } finally {
      setBusy(false);
    }
  };

  const scanCameras = async () => {
    setError(null);
    setScanning(true);
    try {
      const list = await listCameras();
      setCams(list);
      if (!list.some((c) => c.deviceId === camId)) setCamId("");
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setScanning(false);
    }
  };

  const selCam = cams.find((c) => c.deviceId === camId);
  const zoomMin = selCam?.zoomMin ?? cams.filter((c) => c.facing !== "user").reduce<number | undefined>((m, c) => (c.zoomMin != null && (m == null || c.zoomMin < m) ? c.zoomMin : m), undefined);

  const stop = () => {
    sensors.current.stop();
    video.current.stop();
    wakeLock.current?.release?.();
    wakeLock.current = null;
    setRunning(false);
    setVStats(emptyVideoStats);
  };

  useEffect(() => () => {
    sensors.current.stop();
    video.current.stop();
  }, []);

  useEffect(() => {
    if (running) video.current.setQuality(quality);
  }, [quality, running]);

  const fire = (down: boolean) => {
    setFiring(down);
    sensors.current.button("fire", down);
    if (down) navigator.vibrate?.(12);
  };

  const overall =
    sStats.state === "open" && (!sendVideo || vStats.state === "open")
      ? "open"
      : sStats.state === "idle"
        ? "idle"
        : sStats.state === "connecting"
          ? "connecting"
          : "error";

  return (
    <div className="mx-auto flex min-h-dvh max-w-md flex-col bg-zinc-950 px-4 pb-6 pt-4 text-zinc-100">
      <header className="mb-4 flex items-center justify-between">
        <div>
          <h1 className="text-lg font-bold tracking-tight">
            Aim<span className="text-emerald-400">Link</span>
          </h1>
          <p className="text-[11px] text-zinc-500">Phone → PC orientation + camera streamer</p>
        </div>
        <div className="flex items-center gap-2 rounded-full bg-zinc-900 px-3 py-1.5 text-xs ring-1 ring-zinc-800">
          <Dot state={calActive ? "connecting" : overall} />
          {calActive
            ? "Calibrating"
            : overall === "open"
              ? "Streaming"
              : overall === "idle"
                ? "Idle"
                : overall === "connecting"
                  ? "Connecting…"
                  : "No link"}
        </div>
      </header>

      {!secure && (
        <div className="mb-3 rounded-xl bg-amber-500/10 p-3 text-xs text-amber-200 ring-1 ring-amber-500/30">
          This page is not in a secure context, so sensors and camera are blocked. Open it from the Python server:{" "}
          <span className="font-mono">https://&lt;pc-ip&gt;:8443</span> and accept the certificate warning.
        </div>
      )}

      {error && (
        <div className="mb-3 rounded-xl bg-rose-500/10 p-3 text-xs text-rose-200 ring-1 ring-rose-500/30">{error}</div>
      )}

      {!running && (
        <div className="mb-3 grid grid-cols-2 gap-1 rounded-xl bg-zinc-900 p-1 ring-1 ring-zinc-800">
          {(["aim", "calibrate"] as const).map((t) => (
            <button
              key={t}
              type="button"
              disabled={calActive && t !== tab}
              onClick={() => setTab(t)}
              className={`rounded-lg py-2 text-sm font-semibold transition disabled:opacity-40 ${tab === t ? "bg-zinc-100 text-zinc-900" : "text-zinc-400 active:bg-zinc-800"}`}
            >
              {t === "aim" ? "Aim" : "Calibrate camera"}
            </button>
          ))}
        </div>
      )}

      {/* camera preview (always mounted so the stream can attach) */}
      <div className={`${running && sendVideo && showPreview ? "block" : "hidden"} relative mb-3 overflow-hidden rounded-2xl bg-black ring-1 ring-zinc-800`}>
        <video ref={videoEl} className="aspect-[4/3] w-full object-cover" playsInline muted />
        <div className="absolute left-2 top-2 rounded-md bg-black/60 px-2 py-0.5 font-mono text-[10px] text-zinc-300">
          {vStats.width}×{vStats.height}
        </div>
      </div>

      {!running && tab === "calibrate" && (
        <CalibrationScreen
          server={server}
          setServer={setServer}
          cams={cams}
          camId={camId}
          setCamId={setCamId}
          zoom={zoom}
          setZoom={setZoom}
          resIdx={resIdx}
          setResIdx={setResIdx}
          scanning={scanning}
          scanCameras={scanCameras}
          onActiveChange={setCalActive}
          secure={secure}
        />
      )}

      {!running && tab === "aim" && (
        <section className="space-y-3">
          <Field label="PC server (host:port)" hint="Shown in the Python console. The phone must be on the same Wi-Fi.">
            <input className={inputCls} value={server} onChange={(e) => setServer(e.target.value)} inputMode="url" autoCapitalize="none" spellCheck={false} />
          </Field>

          <SetupPicker server={server} />

          <div className="grid grid-cols-2 gap-3">
            <Field label="Orientation source">
              <select className={inputCls} value={source} onChange={(e) => setSource(e.target.value as SensorSource)}>
                <option value="abs">Absolute (gyro+compass)</option>
                <option value="rel">Relative (gyro, no compass) ★</option>
                <option value="dev">DeviceOrientation</option>
              </select>
            </Field>
            <Field label="Sensor rate">
              <select className={inputCls} value={hz} onChange={(e) => setHz(+e.target.value)}>
                <option value={30}>30 Hz</option>
                <option value={60}>60 Hz</option>
                <option value={100}>100 Hz</option>
                <option value={200}>200 Hz</option>
              </select>
            </Field>
          </div>

          <label className="flex items-center justify-between rounded-lg bg-zinc-900 px-3 py-2.5 ring-1 ring-zinc-800">
            <span className="text-sm">Send gyro / accel data too</span>
            <input type="checkbox" checked={motion} onChange={(e) => setMotion(e.target.checked)} className="h-4 w-4 accent-emerald-500" />
          </label>

          <label className="flex items-center justify-between rounded-lg bg-zinc-900 px-3 py-2.5 ring-1 ring-zinc-800">
            <span className="text-sm">Send camera video</span>
            <input type="checkbox" checked={sendVideo} onChange={(e) => setSendVideo(e.target.checked)} className="h-4 w-4 accent-emerald-500" />
          </label>

          {sendVideo && (
            <div className="space-y-3 rounded-xl bg-zinc-900/50 p-3 ring-1 ring-zinc-800">
              <div className="grid grid-cols-2 gap-3">
                <Field label="Resolution">
                  <select className={inputCls} value={resIdx} onChange={(e) => setResIdx(+e.target.value)}>
                    {RESOLUTIONS.map((r, i) => (
                      <option key={r.label} value={i}>{r.label}</option>
                    ))}
                  </select>
                </Field>
                <Field label="Max FPS">
                  <select className={inputCls} value={fps} onChange={(e) => setFps(+e.target.value)}>
                    <option value={15}>15</option>
                    <option value={30}>30</option>
                    <option value={60}>60</option>
                  </select>
                </Field>
                <Field label={`JPEG quality ${Math.round(quality * 100)}%`}>
                  <input type="range" min={0.2} max={0.95} step={0.05} value={quality} onChange={(e) => setQuality(+e.target.value)} className="mt-2 w-full accent-emerald-500" />
                </Field>
              </div>

              <div className="space-y-2 border-t border-zinc-800 pt-3">
                <button
                  type="button"
                  onClick={scanCameras}
                  disabled={scanning || running}
                  className="w-full rounded-lg bg-zinc-800 px-3 py-2 text-sm font-medium text-zinc-100 active:bg-zinc-700 disabled:opacity-50"
                >
                  {scanning ? "Scanning…" : cams.length ? `Rescan cameras (${cams.length} found)` : "Scan all cameras"}
                </button>
                {cams.length > 0 && (
                  <Field label="Device" hint="Pick a specific lens (default: back camera).">
                    <select className={inputCls} value={camId} onChange={(e) => setCamId(e.target.value)}>
                      <option value="">Auto (use Back / Front)</option>
                      {cams.map((c) => (
                        <option key={c.deviceId} value={c.deviceId}>
                          {c.label} [{c.facing}]{c.zoomMin != null ? ` zoom ${c.zoomMin}–${c.zoomMax}x` : ""}
                        </option>
                      ))}
                    </select>
                  </Field>
                )}
                {zoomMin != null && zoomMin < 1 && (
                  <div className="flex gap-2">
                    <button type="button" onClick={() => setZoom(zoomMin)} className={`flex-1 rounded-lg px-3 py-2 text-sm ring-1 ${zoom < 1 ? "bg-emerald-500 text-emerald-950 ring-emerald-500" : "bg-zinc-900 ring-zinc-800"}`}>{zoomMin}x wide</button>
                    <button type="button" onClick={() => setZoom(1)} className={`flex-1 rounded-lg px-3 py-2 text-sm ring-1 ${zoom === 1 ? "bg-emerald-500 text-emerald-950 ring-emerald-500" : "bg-zinc-900 ring-zinc-800"}`}>1x normal</button>
                  </div>
                )}
                {cams.length > 0 && zoomMin == null && (
                  <p className="text-[11px] text-zinc-600">No camera reports a zoom below 1x. If the ultra-wide is not in the device list, Chrome is not exposing it on this phone.</p>
                )}
              </div>
            </div>
          )}

          <button
            onClick={start}
            disabled={busy}
            className="mt-2 w-full rounded-2xl bg-emerald-500 py-4 text-base font-bold text-emerald-950 shadow-lg shadow-emerald-500/20 transition active:scale-[0.98] disabled:opacity-60"
          >
            {busy ? "Starting…" : "Connect & start streaming"}
          </button>

          <p className="text-center text-[11px] leading-relaxed text-zinc-600">
            Sensor data and video use two separate connections, and every sample carries the phone's own capture timestamp,
            so video lag never delays your aim. No calibration needed: the marker gives your position and the compass
            heading whenever the camera sees it. ★ Relative needs no magnetometer - indoors the compass is the weak link.
          </p>
        </section>
      )}

      {running && (
        <section className="flex flex-1 flex-col gap-3">
          <div className="rounded-2xl bg-zinc-900 p-3 ring-1 ring-zinc-800">
            <PhoneModel getQuat={getQuat} />
            <div className="mt-1 grid grid-cols-2 gap-2 text-center">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-zinc-500">Aim heading (from N)</div>
                <div className="font-mono text-xl text-emerald-300">{aim.heading.toFixed(1)}°</div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-zinc-500">Aim elevation</div>
                <div className="font-mono text-xl text-sky-300">{aim.elev.toFixed(1)}°</div>
              </div>
            </div>
            <div className="mt-2 truncate text-center text-[10px] text-zinc-500">
              <Dot state={sStats.state} /> {sStats.active}
              {sStats.error && <span className="ml-1 text-amber-300">· {sStats.error}</span>}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <Stat label="Sensor" value={sStats.hz} unit="Hz" warn={sStats.hz < hz * 0.5} />
            <Stat label="Ping" value={sStats.rttMs == null ? "–" : sStats.rttMs.toFixed(0)} unit="ms" warn={(sStats.rttMs ?? 0) > 40} />
            <Stat label="Video" value={vStats.fps} unit="fps" />
            <Stat label="Bitrate" value={(vStats.kbps / 1000).toFixed(1)} unit="Mb/s" />
            <Stat label="Encode" value={vStats.encodeMs.toFixed(0)} unit="ms" warn={vStats.encodeMs > 30} />
            <Stat label="Dropped" value={vStats.dropped} unit="/s" warn={vStats.dropped > 5} />
          </div>

          <div className="mt-auto grid grid-cols-2 gap-3 pt-2">
            <button
              onClick={() => {
                sensors.current.button("calibrate", true);
                navigator.vibrate?.([20, 40, 20]);
              }}
              className="rounded-2xl bg-zinc-800 py-4 text-sm font-semibold ring-1 ring-zinc-700 active:bg-zinc-700"
            >
              ◎ Re-centre (optional)
            </button>
            <button
              onClick={() => setShowPreview((p) => !p)}
              disabled={!sendVideo}
              className="rounded-2xl bg-zinc-800 py-4 text-sm font-semibold ring-1 ring-zinc-700 active:bg-zinc-700 disabled:opacity-40"
            >
              {showPreview ? "Hide preview" : "Show preview"}
            </button>
            <button
              type="button"
              onClick={() => sensors.current.setMouseEnabled(!mouseEnabled)}
              disabled={!mouseAvailable || sStats.state !== "open"}
              aria-pressed={mouseEnabled}
              className={`col-span-2 justify-self-center rounded-xl px-5 py-2 text-xs font-semibold ring-1 transition disabled:opacity-40 ${
                mouseEnabled
                  ? "bg-emerald-500 text-emerald-950 ring-emerald-500 active:bg-emerald-400"
                  : "bg-zinc-800 text-zinc-300 ring-zinc-700 active:bg-zinc-700"
              }`}
            >
              Mouse {mouseEnabled ? "ON" : "OFF"}
            </button>
            <button
              onPointerDown={(e) => {
                (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
                fire(true);
              }}
              onPointerUp={() => fire(false)}
              onPointerCancel={() => fire(false)}
              onContextMenu={(e) => e.preventDefault()}
              className={`col-span-2 touch-none select-none rounded-3xl py-20 text-2xl font-black tracking-widest transition ${
                firing ? "scale-[0.98] bg-rose-400 text-rose-950" : "bg-rose-600 text-white shadow-lg shadow-rose-600/30"
              }`}
            >
              FIRE
            </button>
            <TouchPad
              onPad={(m) => sensors.current.pad(m)}
              onMouseInput={(m) => sensors.current.mouseInput(m)}
              game={gameOpen}
              mouseMode={mouseEnabled}
            />
            <button onClick={stop} className="col-span-2 rounded-2xl py-3 text-sm text-zinc-400 ring-1 ring-zinc-800 active:bg-zinc-900">
              Stop &amp; disconnect
            </button>
          </div>
        </section>
      )}
    </div>
  );
}
