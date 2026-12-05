import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchConfigs, type ConfigItem } from "../lib/configs";
import {
  calCancel,
  calFinish,
  calProfiles,
  calShotUrl,
  calStart,
  calStatus,
  cameraKey,
  type CalResult,
  type CalStatus,
  type GateName,
  type ProfileSummary,
} from "../lib/calibration";
import { RESOLUTIONS, VideoStreamer, type CameraInfo } from "../lib/video";

const inputCls =
  "w-full rounded-lg bg-zinc-900 px-3 py-2.5 text-sm text-zinc-100 ring-1 ring-zinc-800 outline-none focus:ring-emerald-500";

const GATES: { id: GateName; label: string }[] = [
  { id: "found", label: "Board" },
  { id: "size", label: "Size" },
  { id: "exposure", label: "Light" },
  { id: "sharp", label: "Sharp" },
  { id: "steady", label: "Steady" },
  { id: "new", label: "New pose" },
];

const ratingColor: Record<string, string> = {
  excellent: "text-emerald-300",
  good: "text-emerald-300",
  fair: "text-amber-300",
  poor: "text-rose-300",
};

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-zinc-400">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-[11px] leading-snug text-zinc-600">{hint}</span>}
    </label>
  );
}

function fmtDate(s?: string) {
  return s ? s.slice(0, 16) : "";
}

export interface CalibrationScreenProps {
  server: string;
  setServer: (s: string) => void;
  cams: CameraInfo[];
  camId: string;
  setCamId: (id: string) => void;
  zoom: number;
  setZoom: (z: number) => void;
  resIdx: number;
  setResIdx: (i: number) => void;
  scanning: boolean;
  scanCameras: () => void;
  onActiveChange: (active: boolean) => void;
  secure: boolean;
}

/**
 * Camera-intrinsics calibration. The phone streams its (chosen) camera to the PC; the PC finds the chessboard,
 * picks ~30 sharp, steady, different views by itself, throws the bad ones away, runs cv2.calibrateCamera and writes the
 * result into that camera's profile file (server/calibration/<camera>.json).
 */
export default function CalibrationScreen(p: CalibrationScreenProps) {
  const { server, onActiveChange } = p;
  const video = useRef(new VideoStreamer());
  const videoEl = useRef<HTMLVideoElement>(null);
  const wakeLock = useRef<any>(null);
  const lastAccepted = useRef(0);

  const [boards, setBoards] = useState<ConfigItem[]>([]);
  const [boardId, setBoardId] = useState("");
  const [boardErr, setBoardErr] = useState<string | null>(null);
  const [profiles, setProfiles] = useState<ProfileSummary[]>([]);
  const [target, setTarget] = useState(30);

  const [active, setActive] = useState(false); // a session is running (camera open + server collecting)
  const [starting, setStarting] = useState(false);
  const [status, setStatus] = useState<CalStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [flash, setFlash] = useState(false);
  const [linkLost, setLinkLost] = useState(false);

  const wsBase = useMemo(() => `wss://${server.trim().replace(/^(wss?|https?):\/\//, "").replace(/\/$/, "")}`, [server]);

  // ---- boards (chessboard marker files on the PC) and already-calibrated cameras
  const loadLists = useCallback(async () => {
    try {
      const cfg = await fetchConfigs(server);
      const list = cfg.markers.filter((m) => m.type === "chessboard" || m.error);
      setBoards(list);
      setBoardId((cur) => {
        if (cur && list.some((m) => m.id === cur && !m.error)) return cur;
        const act = list.find((m) => m.id === cfg.active.marker && !m.error);
        return (act ?? list.find((m) => !m.error))?.id ?? "";
      });
      setBoardErr(null);
    } catch (e: any) {
      setBoards([]);
      setBoardErr(
        window.isSecureContext
          ? `Could not reach the PC server at ${server}. ${e?.message ?? ""}`
          : "Open this page from the Python server (https://<pc-ip>:8443)."
      );
    }
    try {
      setProfiles(await calProfiles(server));
    } catch {
      /* optional */
    }
  }, [server]);

  useEffect(() => {
    if (active) return;
    const t = window.setTimeout(loadLists, 350);
    return () => clearTimeout(t);
  }, [loadLists, active]);

  // ---- polling while a session is open
  const stopVideo = useCallback(() => {
    video.current.stop();
    wakeLock.current?.release?.();
    wakeLock.current = null;
  }, []);

  useEffect(() => {
    if (!active) return;
    let busy = false;
    let fails = 0;
    const id = window.setInterval(async () => {
      if (busy) return;
      busy = true;
      try {
        const s = await calStatus(server);
        fails = 0;
        setLinkLost(false);
        setStatus(s);
        if ((s.accepted_seq ?? 0) > lastAccepted.current) {
          lastAccepted.current = s.accepted_seq ?? 0;
          setFlash(true);
          window.setTimeout(() => setFlash(false), 220);
          navigator.vibrate?.(25);
        }
        if (s.phase === "done" || s.phase === "error") {
          stopVideo(); // finished: free the camera
          if (s.phase === "done") navigator.vibrate?.([60, 40, 60]);
        }
        if (s.phase === "idle") setActive(false);
      } catch {
        if (++fails > 8) setLinkLost(true);
      } finally {
        busy = false;
      }
    }, 170);
    return () => clearInterval(id);
  }, [active, server, stopVideo]);

  useEffect(() => onActiveChange(active), [active, onActiveChange]);

  useEffect(
    () => () => {
      video.current.stop();
      wakeLock.current?.release?.();
    },
    []
  );

  // ---- actions
  const begin = async () => {
    setError(null);
    setStarting(true);
    setStatus(null);
    lastAccepted.current = 0;
    try {
      if (!boardId) throw new Error("Pick a chessboard first (add one to server/configs/markers/).");
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera needs HTTPS. Open the page from the Python server (https://<pc-ip>:8443).");
      const r = RESOLUTIONS[p.resIdx];
      await video.current.start(
        `${wsBase}/ws/video`,
        { facing: "environment", deviceId: p.camId || undefined, zoom: p.zoom !== 1 ? p.zoom : undefined, width: r.w, height: r.h, fps: 10, quality: 0.9 },
        videoEl.current!
      );
      const t0 = Date.now();
      while (video.current.stats.state !== "open") {
        if (Date.now() - t0 > 8000) throw new Error(`Could not open the video connection to ${p.server}. Is the server running and reachable?`);
        await new Promise((r) => setTimeout(r, 100));
      }
      try {
        wakeLock.current = await (navigator as any).wakeLock?.request("screen");
      } catch {
        /* optional */
      }
      const s = await calStart(server, boardId, target);
      setStatus(s);
      setActive(true);
    } catch (e: any) {
      setError(e?.message ?? String(e));
      stopVideo();
    } finally {
      setStarting(false);
    }
  };

  const close = async () => {
    stopVideo();
    setActive(false);
    setStatus(null);
    try {
      await calCancel(server);
    } catch {
      /* server gone */
    }
    loadLists();
  };

  const finishNow = async () => {
    try {
      await calFinish(server);
    } catch (e: any) {
      setError(e?.message ?? String(e));
    }
  };

  // ---- derived
  const selCam = p.cams.find((c) => c.deviceId === p.camId);
  const selKey = selCam ? cameraKey(selCam.label, p.zoom) : null;
  const selProfile = selKey ? profiles.find((x) => x.key === selKey) : undefined;
  const res = RESOLUTIONS[p.resIdx];
  const zoomMin =
    selCam?.zoomMin ??
    p.cams.filter((c) => c.facing !== "user").reduce<number | undefined>((m, c) => (c.zoomMin != null && (m == null || c.zoomMin < m) ? c.zoomMin : m), undefined);
  const board = boards.find((b) => b.id === boardId);

  const phase = status?.phase;
  const collecting = active && phase !== "done" && phase !== "error";
  const finished = active && (phase === "done" || phase === "error");
  const live = status?.live;
  const size = status?.size ?? null;
  const count = status?.count ?? 0;
  const tgt = status?.target ?? target;

  return (
    <div className="space-y-3">
      {error && <div className="rounded-xl bg-rose-500/10 p-3 text-xs text-rose-200 ring-1 ring-rose-500/30">{error}</div>}

      {/* live camera + overlay: always mounted so the stream can attach */}
      <div className={`${collecting ? "block" : "hidden"} relative overflow-hidden rounded-2xl bg-black ring-1 ring-zinc-800`} style={{ aspectRatio: size ? `${size[0]} / ${size[1]}` : "4 / 3" }}>
        <video ref={videoEl} className="absolute inset-0 h-full w-full object-contain" playsInline muted />
        {size && live?.found && live.quad && (
          <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox={`0 0 ${size[0]} ${size[1]}`}>
            <polygon
              points={live.quad.map(([x, y]) => `${x * size[0]},${y * size[1]}`).join(" ")}
              fill={live.ok ? "rgba(52,211,153,0.12)" : "rgba(251,191,36,0.08)"}
              stroke={live.ok ? "#34d399" : "#fbbf24"}
              strokeWidth={size[0] / 160}
              strokeLinejoin="round"
            />
            {live.corners?.map(([x, y], i) => (
              <circle key={i} cx={x * size[0]} cy={y * size[1]} r={size[0] / 230} fill={live.ok ? "#34d399" : "#fbbf24"} />
            ))}
          </svg>
        )}
        <div className={`pointer-events-none absolute inset-0 bg-white transition-opacity duration-200 ${flash ? "opacity-60" : "opacity-0"}`} />
        <div className="absolute left-2 top-2 rounded-md bg-black/60 px-2 py-0.5 font-mono text-[10px] text-zinc-300">
          {size ? `${size[0]}×${size[1]}` : "…"}
        </div>
        {status?.phase === "computing" && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/70 text-sm font-semibold text-emerald-300">Calibrating…</div>
        )}
      </div>

      {/* ---------------------------------------------------------------- setup */}
      {!active && (
        <section className="space-y-3">
          <div className="rounded-xl bg-zinc-900/50 p-3 text-[12px] leading-relaxed text-zinc-400 ring-1 ring-zinc-800">
            Pick the camera, press <b className="text-zinc-200">Start</b>, then hover the phone over your chessboard and move it slowly (also tilt it).
            The PC takes about {target} photos by itself and skips the bad ones (blurry, moving, too similar, bad light). Result: lens intrinsics saved
            to that camera's file.
          </div>

          <Field label="PC server (host:port)">
            <input className={inputCls} value={server} onChange={(e) => p.setServer(e.target.value)} inputMode="url" autoCapitalize="none" spellCheck={false} />
          </Field>

          <div className="space-y-2 rounded-xl bg-zinc-900/50 p-3 ring-1 ring-zinc-800">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Chessboard</div>
              <button type="button" onClick={loadLists} className="rounded-md bg-zinc-800 px-2.5 py-1 text-[11px] font-medium text-zinc-200 active:bg-zinc-700">
                ↻ Refresh
              </button>
            </div>
            {boardErr && <div className="rounded-lg bg-rose-500/10 p-2 text-[11px] text-rose-200 ring-1 ring-rose-500/30">{boardErr}</div>}
            {!boardErr && boards.length === 0 && (
              <p className="text-[11px] text-amber-300">No chessboard files found. Add one to server/configs/markers/ (type "chessboard").</p>
            )}
            {boards.length > 0 && (
              <>
                <select className={inputCls} value={boardId} onChange={(e) => setBoardId(e.target.value)}>
                  {boards.map((b) => (
                    <option key={b.id} value={b.id} disabled={!!b.error}>
                      {b.name}
                      {b.error ? " (invalid file)" : ""}
                    </option>
                  ))}
                </select>
                {board?.summary && <p className="text-[11px] leading-snug text-zinc-500">{board.summary.split(" · ").slice(0, 2).join(" · ")}</p>}
                <p className="text-[11px] leading-snug text-zinc-600">
                  Inner corners and square size come from that file. Measure the printout: wrong square size = wrong scale later (the intrinsics stay fine).
                </p>
              </>
            )}
          </div>

          <div className="space-y-3 rounded-xl bg-zinc-900/50 p-3 ring-1 ring-zinc-800">
            <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Camera</div>
            <button
              type="button"
              onClick={p.scanCameras}
              disabled={p.scanning}
              className="w-full rounded-lg bg-zinc-800 px-3 py-2 text-sm font-medium text-zinc-100 active:bg-zinc-700 disabled:opacity-50"
            >
              {p.scanning ? "Scanning…" : p.cams.length ? `Rescan cameras (${p.cams.length} found)` : "Scan all cameras"}
            </button>
            {p.cams.length > 0 && (
              <Field label="Device" hint="Each camera (and zoom) has its own calibration file on the PC.">
                <select className={inputCls} value={p.camId} onChange={(e) => p.setCamId(e.target.value)}>
                  <option value="">Auto (back camera)</option>
                  {p.cams.map((c) => (
                    <option key={c.deviceId} value={c.deviceId}>
                      {c.label} [{c.facing}]{c.zoomMin != null ? ` zoom ${c.zoomMin}–${c.zoomMax}x` : ""}
                    </option>
                  ))}
                </select>
              </Field>
            )}
            {zoomMin != null && zoomMin < 1 && (
              <div className="flex gap-2">
                <button type="button" onClick={() => p.setZoom(zoomMin)} className={`flex-1 rounded-lg px-3 py-2 text-sm ring-1 ${p.zoom < 1 ? "bg-emerald-500 text-emerald-950 ring-emerald-500" : "bg-zinc-900 ring-zinc-800"}`}>
                  {zoomMin}x wide
                </button>
                <button type="button" onClick={() => p.setZoom(1)} className={`flex-1 rounded-lg px-3 py-2 text-sm ring-1 ${p.zoom === 1 ? "bg-emerald-500 text-emerald-950 ring-emerald-500" : "bg-zinc-900 ring-zinc-800"}`}>
                  1x normal
                </button>
              </div>
            )}
            <div className="grid grid-cols-2 gap-3">
              <Field label="Resolution">
                <select className={inputCls} value={p.resIdx} onChange={(e) => p.setResIdx(+e.target.value)}>
                  {RESOLUTIONS.map((r, i) => (
                    <option key={r.label} value={i}>
                      {r.label}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Photos">
                <select className={inputCls} value={target} onChange={(e) => setTarget(+e.target.value)}>
                  {[20, 30, 40, 50].map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
            <p className="text-[11px] leading-snug text-zinc-600">
              Calibrate at the resolution you stream with. Intrinsics are tied to it (the PC rescales for the same aspect ratio only).
            </p>

            {/* what file will this camera use? */}
            <div className="rounded-lg bg-zinc-950/60 p-2.5 ring-1 ring-zinc-800">
              <div className="text-[10px] uppercase tracking-wider text-zinc-500">Calibration file</div>
              {selKey ? (
                <>
                  <div className="mt-0.5 break-all font-mono text-[11px] text-zinc-300">calibration/{selKey}.json</div>
                  {selProfile ? (
                    <div className="mt-1 text-[11px] leading-snug text-zinc-400">
                      <span className="text-emerald-300">Calibrated</span> · RMS {selProfile.rms?.toFixed(2) ?? "?"}px
                      {selProfile.rating ? ` (${selProfile.rating})` : ""} · {selProfile.views ?? "?"} views
                      {selProfile.image_size ? ` · ${selProfile.image_size[0]}×${selProfile.image_size[1]}` : ""}
                      {selProfile.date ? ` · ${fmtDate(selProfile.date)}` : ""}
                      {selProfile.image_size && selProfile.image_size[0] !== res.w && (
                        <span className="mt-0.5 block text-amber-300">
                          Calibrated at {selProfile.image_size[0]}×{selProfile.image_size[1]}; you will stream {res.w}×{res.h}. Starting overwrites it.
                        </span>
                      )}
                    </div>
                  ) : (
                    <div className="mt-1 text-[11px] text-amber-300">No intrinsics for this camera yet.</div>
                  )}
                </>
              ) : (
                <div className="mt-0.5 text-[11px] leading-snug text-zinc-500">
                  {p.camId === "" ? "Auto camera: the file is chosen from the lens name as soon as it opens (shown once running)." : "–"} Scan cameras to see which file each lens uses.
                </div>
              )}
            </div>
            {profiles.length > 0 && (
              <details className="text-[11px] text-zinc-500">
                <summary className="cursor-pointer select-none">{profiles.length} calibrated camera file{profiles.length > 1 ? "s" : ""} on the PC</summary>
                <ul className="mt-1 space-y-0.5 font-mono text-[10px] text-zinc-400">
                  {profiles.map((x) => (
                    <li key={x.key} className="break-all">
                      {x.key} · {x.rms?.toFixed(2)}px · {x.image_size?.join("×")}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>

          <button
            onClick={begin}
            disabled={starting || !boardId}
            className="mt-1 w-full rounded-2xl bg-emerald-500 py-4 text-base font-bold text-emerald-950 shadow-lg shadow-emerald-500/20 transition active:scale-[0.98] disabled:opacity-60"
          >
            {starting ? "Opening camera…" : "Start calibration"}
          </button>
          {!p.secure && <p className="text-center text-[11px] text-amber-300">Not a secure page: the camera is blocked. Open https://&lt;pc-ip&gt;:8443.</p>}
        </section>
      )}

      {/* ---------------------------------------------------------------- collecting */}
      {collecting && status && (
        <section className="space-y-3">
          <div>
            <div className="mb-1 flex items-end justify-between">
              <div className="font-mono text-2xl font-bold leading-none text-zinc-100">
                {count}
                <span className="text-sm font-normal text-zinc-500"> / {tgt}</span>
              </div>
              <div className="max-w-[60%] truncate text-right text-[10px] text-zinc-500">
                {status.camera ? <span className="font-mono">{status.camera.key}</span> : "waiting for video…"}
              </div>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-zinc-800">
              <div className="h-full rounded-full bg-emerald-400 transition-all duration-300" style={{ width: `${Math.min(100, (count / tgt) * 100)}%` }} />
            </div>
          </div>

          {linkLost && <div className="rounded-lg bg-rose-500/10 p-2 text-[11px] text-rose-200 ring-1 ring-rose-500/30">Lost the connection to the PC server.</div>}
          {!linkLost && (!status.video.connected || (status.video.age_s ?? 0) > 3) && (
            <div className="rounded-lg bg-amber-500/10 p-2 text-[11px] text-amber-200 ring-1 ring-amber-500/30">No video reaching the PC - check Wi-Fi / that this tab stays in the foreground.</div>
          )}

          <div className={`rounded-xl p-3 text-sm font-medium ring-1 ${live?.ok ? "bg-emerald-500/10 text-emerald-200 ring-emerald-500/30" : live?.found ? "bg-amber-500/10 text-amber-200 ring-amber-500/30" : "bg-zinc-900 text-zinc-300 ring-zinc-800"}`}>
            {status.message}
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {GATES.map((g) => {
              const v = live?.gates?.[g.id];
              return (
                <div
                  key={g.id}
                  className={`rounded-lg px-2 py-1.5 text-center text-[11px] ring-1 ${v === true ? "bg-emerald-500/10 text-emerald-300 ring-emerald-500/30" : v === false ? "bg-rose-500/10 text-rose-300 ring-rose-500/30" : "bg-zinc-900 text-zinc-600 ring-zinc-800"}`}
                >
                  {v === true ? "✓" : v === false ? "✗" : "·"} {g.label}
                </div>
              );
            })}
          </div>

          <div className="flex gap-3 rounded-xl bg-zinc-900 p-3 ring-1 ring-zinc-800">
            <div className="grid shrink-0 grid-cols-3 gap-0.5" title="Where the board has been seen in the picture">
              {(status.coverage ?? Array(9).fill(0)).map((v, i) => (
                <div key={i} className="h-5 w-5 rounded-[3px] ring-1 ring-zinc-800" style={{ background: `rgba(52,211,153,${0.08 + 0.85 * v})` }} />
              ))}
            </div>
            <div className="min-w-0 flex-1">
              <div className="text-[12px] leading-snug text-zinc-200">{status.hint}</div>
              <div className="mt-1 text-[10px] text-zinc-500">
                tilted views: {status.tilted ?? 0}/{count}
              </div>
            </div>
          </div>

          {count > 0 && (
            <div className="-mx-1 flex gap-1.5 overflow-x-auto px-1 pb-1">
              {Array.from({ length: count }, (_, i) => count - 1 - i).map((i) => (
                <img key={`${status.session}-${i}`} src={calShotUrl(server, i, status.session ?? 0)} alt={`shot ${i + 1}`} className="h-12 w-auto shrink-0 rounded-md ring-1 ring-zinc-800" />
              ))}
            </div>
          )}

          {status.rejects && (
            <div className="text-[11px] leading-relaxed text-zinc-600">
              Skipped frames: {Object.entries(status.rejects).map(([k, v]) => `${k} ${v}`).join(" · ")}
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 pt-1">
            <button onClick={close} className="rounded-2xl bg-zinc-800 py-3 text-sm font-semibold text-zinc-100 active:scale-[0.98]">
              Cancel
            </button>
            <button
              onClick={finishNow}
              disabled={count < (status.min_to_finish ?? 12) || phase === "computing"}
              className="rounded-2xl bg-emerald-500 py-3 text-sm font-bold text-emerald-950 active:scale-[0.98] disabled:opacity-40"
            >
              Finish now
            </button>
          </div>
          <p className="text-center text-[10px] text-zinc-600">Finish now needs at least {status.min_to_finish ?? 12} photos.</p>
        </section>
      )}

      {active && !status && <div className="py-6 text-center text-sm text-zinc-500">Starting…</div>}

      {/* ---------------------------------------------------------------- result */}
      {finished && status?.result && <Result r={status.result} onClose={close} />}
    </div>
  );
}

function Result({ r, onClose }: { r: CalResult; onClose: () => void }) {
  const ok = r.ok && r.saved;
  return (
    <section className="space-y-3">
      <div className={`rounded-2xl p-4 ring-1 ${ok ? "bg-emerald-500/10 ring-emerald-500/30" : "bg-rose-500/10 ring-rose-500/30"}`}>
        <div className={`text-base font-bold ${ok ? "text-emerald-200" : "text-rose-200"}`}>{ok ? "Calibration saved" : "Calibration not saved"}</div>
        {ok ? (
          <>
            <div className="mt-1 text-sm text-zinc-200">
              Reprojection error <span className="font-mono">{r.rms?.toFixed(3)} px</span> ·{" "}
              <span className={`font-semibold ${ratingColor[r.rating ?? ""] ?? ""}`}>{r.rating}</span>
            </div>
            <div className="mt-1 break-all font-mono text-[11px] text-zinc-400">server/{r.profile_file}</div>
          </>
        ) : (
          <div className="mt-1 text-sm leading-snug text-rose-100">{r.error ?? "Unknown error"}</div>
        )}
      </div>

      {r.fx != null && (
        <div className="grid grid-cols-2 gap-2">
          {[
            ["fx", r.fx?.toFixed(1)],
            ["fy", r.fy?.toFixed(1)],
            ["cx", r.cx?.toFixed(1)],
            ["cy", r.cy?.toFixed(1)],
            ["Horizontal FOV", `${r.hfov_deg}°`],
            ["Image", r.image_size?.join(" × ")],
            ["Views used", `${r.views_used} / ${r.views_total}`],
            ["Distortion model", r.model],
          ].map(([k, v]) => (
            <div key={k} className="rounded-xl bg-zinc-900 p-2.5 ring-1 ring-zinc-800">
              <div className="text-[10px] uppercase tracking-wider text-zinc-500">{k}</div>
              <div className="mt-0.5 font-mono text-sm text-zinc-100">{v}</div>
            </div>
          ))}
        </div>
      )}
      {r.dist && (
        <div className="rounded-xl bg-zinc-900 p-2.5 ring-1 ring-zinc-800">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">Distortion (k1 k2 p1 p2 k3)</div>
          <div className="mt-0.5 break-all font-mono text-[11px] text-zinc-300">{r.dist.map((d) => d.toFixed(4)).join("  ")}</div>
        </div>
      )}
      {!!r.views_dropped?.length && (
        <p className="text-[11px] leading-snug text-zinc-500">
          Dropped {r.views_dropped.length} bad view{r.views_dropped.length > 1 ? "s" : ""} after the fit (reprojection error {r.views_dropped.map((d) => d.err.toFixed(1)).join(", ")} px).
        </p>
      )}
      {r.warnings?.map((w) => (
        <div key={w} className="rounded-lg bg-amber-500/10 p-2 text-[11px] leading-snug text-amber-200 ring-1 ring-amber-500/30">
          {w}
        </div>
      ))}
      <button onClick={onClose} className="w-full rounded-2xl bg-emerald-500 py-3.5 text-sm font-bold text-emerald-950 active:scale-[0.98]">
        {ok ? "Done" : "Back"}
      </button>
    </section>
  );
}
