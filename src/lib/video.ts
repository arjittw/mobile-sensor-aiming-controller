import workerSource from "./videoWorker.js?raw";
import { nowEpochMs, toEpochMs } from "./clock";

export const RESOLUTIONS = [
  { label: "640 × 480", w: 640, h: 480 },
  { label: "1280 × 720", w: 1280, h: 720 },
  { label: "1920 × 1080", w: 1920, h: 1080 },
];

export interface VideoOptions {
  facing: "environment" | "user";
  deviceId?: string; // exact camera (overrides facing) - e.g. the 0.5x ultra-wide
  zoom?: number; // 0.5 on phones that expose the ultra-wide as zoom
  width: number;
  height: number;
  fps: number;
  quality: number; // 0.1 - 0.95
}

export interface VideoStats {
  fps: number; // frames actually sent / s
  dropped: number; // frames dropped / s (encoder or socket busy -> we never queue stale frames)
  kbps: number;
  encodeMs: number;
  buffered: number;
  state: "idle" | "connecting" | "open" | "closed" | "error";
  width: number;
  height: number;
}

export interface CameraInfo {
  deviceId: string;
  label: string;
  facing: string; // "environment" | "user" | "?"
  zoomMin?: number;
  zoomMax?: number;
}

/** Ask for permission once, then list every camera (with facing + zoom range when the browser reports it). */
export async function listCameras(): Promise<CameraInfo[]> {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera needs HTTPS.");
  const tmp = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  tmp.getTracks().forEach((t) => t.stop());
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const out: CameraInfo[] = [];
  for (const d of devs) {
    const info: CameraInfo = { deviceId: d.deviceId, label: d.label || "camera", facing: "?" };
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: { deviceId: { exact: d.deviceId } }, audio: false });
      const t = s.getVideoTracks()[0];
      const caps: any = t.getCapabilities?.() ?? {};
      info.facing = t.getSettings().facingMode ?? caps.facingMode?.[0] ?? "?";
      if (caps.zoom) {
        info.zoomMin = caps.zoom.min;
        info.zoomMax = caps.zoom.max;
      }
      s.getTracks().forEach((x) => x.stop());
    } catch {
      /* camera busy / not openable - still list it */
    }
    out.push(info);
  }
  return out;
}

export const emptyVideoStats: VideoStats = {
  fps: 0,
  dropped: 0,
  kbps: 0,
  encodeMs: 0,
  buffered: 0,
  state: "idle",
  width: 0,
  height: 0,
};

export class VideoStreamer {
  stats: VideoStats = { ...emptyVideoStats };
  private worker: Worker | null = null;
  private stream: MediaStream | null = null;
  private video: HTMLVideoElement | null = null;
  private running = false;
  private rvfcHandle: number | null = null;
  private timer: number | null = null;
  private pending = false;

  async start(url: string, opts: VideoOptions, videoEl: HTMLVideoElement) {
    this.stop();
    this.running = true;
    this.video = videoEl;

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        ...(opts.deviceId ? { deviceId: { exact: opts.deviceId } } : { facingMode: { ideal: opts.facing } }),
        width: { ideal: opts.width },
        height: { ideal: opts.height },
        frameRate: { ideal: opts.fps, max: opts.fps },
      },
    });
    if (opts.zoom) {
      try {
        await this.stream.getVideoTracks()[0].applyConstraints({ advanced: [{ zoom: opts.zoom } as any] });
      } catch {
        /* zoom not supported on this camera */
      }
    }
    videoEl.srcObject = this.stream;
    videoEl.muted = true;
    videoEl.playsInline = true;
    await videoEl.play();

    const blob = new Blob([workerSource], { type: "text/javascript" });
    const blobUrl = URL.createObjectURL(blob);
    this.worker = new Worker(blobUrl);
    URL.revokeObjectURL(blobUrl);
    this.worker.onmessage = (e) => {
      const m = e.data;
      if (m.type === "status") {
        this.stats = { ...this.stats, state: m.state };
      } else if (m.type === "stats") {
        this.stats = {
          ...this.stats,
          fps: m.sent,
          dropped: m.dropped,
          kbps: Math.round((m.bytes * 8) / 1000),
          encodeMs: m.encodeMs,
          buffered: m.buffered,
          width: this.video?.videoWidth ?? 0,
          height: this.video?.videoHeight ?? 0,
        };
      }
    };
    // identify the camera ONCE (worker re-sends it after a reconnect) so the PC can pick its calibration profile
    const track = this.stream.getVideoTracks()[0];
    const st: any = track.getSettings?.() ?? {};
    const hello = {
      k: "hello",
      name: track.label || "camera",
      deviceId: opts.deviceId ?? st.deviceId ?? "",
      facing: st.facingMode ?? opts.facing,
      zoom: typeof st.zoom === "number" ? st.zoom : opts.zoom ?? 1,
      w: st.width ?? videoEl.videoWidth,
      h: st.height ?? videoEl.videoHeight,
    };
    this.worker.postMessage({ type: "open", url, quality: opts.quality, hello });
    this.scheduleNext();
  }

  setQuality(q: number) {
    this.worker?.postMessage({ type: "config", quality: q });
  }

  private scheduleNext() {
    const v = this.video;
    if (!this.running || !v) return;
    if ("requestVideoFrameCallback" in v) {
      this.rvfcHandle = (v as any).requestVideoFrameCallback((now: number, meta: any) => {
        // captureTime = when the camera actually captured the frame (not when we got it)
        let t = nowEpochMs();
        if (typeof meta?.captureTime === "number") {
          t = toEpochMs(meta.captureTime);
        } else if (typeof now === "number") {
          t = toEpochMs(now);
        }
        this.grab(t);
        this.scheduleNext();
      });
    } else {
      this.timer = window.setTimeout(() => {
        this.grab(nowEpochMs());
        this.scheduleNext();
      }, 33);
    }
  }

  private async grab(t: number) {
    const v = this.video;
    if (!v || !this.worker || this.pending || v.readyState < 2) return;
    this.pending = true;
    try {
      const bitmap = await createImageBitmap(v);
      const angle = (screen.orientation && screen.orientation.angle) || 0;
      this.worker.postMessage({ type: "frame", bitmap, t, angle }, [bitmap]);
    } catch {
      /* ignore single frame failures */
    } finally {
      this.pending = false;
    }
  }

  stop() {
    this.running = false;
    const v = this.video;
    if (v && this.rvfcHandle != null && "cancelVideoFrameCallback" in v) {
      (v as any).cancelVideoFrameCallback(this.rvfcHandle);
    }
    this.rvfcHandle = null;
    if (this.timer != null) clearTimeout(this.timer);
    this.timer = null;
    this.worker?.postMessage({ type: "close" });
    this.worker?.terminate();
    this.worker = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (v) v.srcObject = null;
    this.video = null;
    this.stats = { ...emptyVideoStats };
  }
}
