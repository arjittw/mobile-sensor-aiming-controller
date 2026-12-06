import { nowEpochMs, toEpochMs } from "./clock";

export type SensorSource = "abs" | "rel" | "dev";

export type MouseInput =
  | { action: "button"; button: "left" | "right"; down: boolean }
  | { action: "scroll"; dy: number }
  | { action: "type"; text: string }
  | { action: "backspace"; count: number };

export interface SensorOptions {
  source: SensorSource;
  hz: number;
  motion: boolean;
}

export type Quat = [number, number, number, number]; // x, y, z, w  (device -> earth rotation)

export interface SensorStats {
  hz: number;
  rttMs: number | null;
  state: "idle" | "connecting" | "open" | "closed" | "error";
  active: string; // which sensor backend is really running
  error: string | null;
}

/** W3C DeviceOrientation (alpha,beta,gamma in degrees, Z-X'-Y'' intrinsic) -> quaternion [x,y,z,w] */
export function eulerToQuat(alphaDeg: number, betaDeg: number, gammaDeg: number): Quat {
  const d = Math.PI / 180;
  const _z = (alphaDeg || 0) * d;
  const _x = (betaDeg || 0) * d;
  const _y = (gammaDeg || 0) * d;
  const cX = Math.cos(_x / 2), sX = Math.sin(_x / 2);
  const cY = Math.cos(_y / 2), sY = Math.sin(_y / 2);
  const cZ = Math.cos(_z / 2), sZ = Math.sin(_z / 2);
  return [
    sX * cY * cZ - cX * sY * sZ,
    cX * sY * cZ + sX * cY * sZ,
    cX * cY * sZ + sX * sY * cZ,
    cX * cY * cZ - sX * sY * sZ,
  ];
}

export class SensorStreamer {
  stats: SensorStats = { hz: 0, rttMs: null, state: "idle", active: "-", error: null };
  latestQ: Quat = [0, 0, 0, 1];
  hasReading = false;
  /** messages from the PC other than pong, e.g. {k:"mode", game:boolean} */
  onServerMsg: ((m: any) => void) | null = null;

  private ws: WebSocket | null = null;
  private url = "";
  private wantOpen = false;
  private reconnect: number | null = null;
  private pingTimer: number | null = null;
  private rateTimer: number | null = null;
  private count = 0;
  private seq = 0;
  private opts: SensorOptions = { source: "abs", hz: 60, motion: true };

  private sensor: any = null;
  private lastSent = 0;
  private lastMotionSent = 0;
  private cleanup: Array<() => void> = [];

  async start(url: string, opts: SensorOptions) {
    this.stop();
    this.url = url;
    this.opts = opts;
    this.wantOpen = true;
    this.stats = { hz: 0, rttMs: null, state: "connecting", active: "-", error: null };

    // iOS needs an explicit permission request from a user gesture
    const DOE: any = (window as any).DeviceOrientationEvent;
    const DME: any = (window as any).DeviceMotionEvent;
    try {
      if (DOE && typeof DOE.requestPermission === "function") await DOE.requestPermission();
      if (DME && typeof DME.requestPermission === "function") await DME.requestPermission();
    } catch (e) {
      this.stats.error = "Motion permission denied: " + String(e);
    }

    this.openSocket();
    this.startSensor();
    if (opts.motion) this.startMotion();

    this.rateTimer = window.setInterval(() => {
      this.stats = { ...this.stats, hz: this.count };
      this.count = 0;
    }, 1000);
    this.pingTimer = window.setInterval(() => this.send({ k: "ping", t: nowEpochMs() }), 1000);
  }

  stop() {
    this.wantOpen = false;
    if (this.reconnect) clearTimeout(this.reconnect);
    this.reconnect = null;
    if (this.pingTimer) clearInterval(this.pingTimer);
    if (this.rateTimer) clearInterval(this.rateTimer);
    this.pingTimer = this.rateTimer = null;
    this.stopSensor();
    this.cleanup.forEach((f) => f());
    this.cleanup = [];
    if (this.ws) {
      this.ws.onclose = null;
      try { this.ws.close(); } catch { /* noop */ }
      this.ws = null;
    }
    this.hasReading = false;
    this.stats = { hz: 0, rttMs: null, state: "idle", active: "-", error: null };
  }

  /** Buttons are sent on the sensor socket so they are never stuck behind video data. */
  button(name: string, down: boolean) {
    this.send({ k: "btn", name, down, t: nowEpochMs() });
  }

  /** Touchpad events. Only "move" may be dropped when the socket is backed up; down/up/tap always go out. */
  pad(msg: { e: string; x: number; y: number; dx: number; dy: number }) {
    this.send({ k: "pad", ...msg, t: nowEpochMs() }, msg.e !== "move");
  }

  setMouseEnabled(enabled: boolean) {
    this.send({ k: "mouse", enabled });
  }

  mouseInput(input: MouseInput) {
    this.send({ k: "mouse_input", ...input }, input.action !== "scroll");
  }

  // ---------------------------------------------------------------- socket
  private openSocket() {
    if (!this.wantOpen) return;
    let ws: WebSocket;
    try {
      ws = new WebSocket(this.url);
    } catch (e) {
      this.stats = { ...this.stats, state: "error", error: String(e) };
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      this.stats = { ...this.stats, state: "open" };
      this.send({
        k: "hello",
        t: nowEpochMs(),
        ua: navigator.userAgent,
        screen: { w: screen.width, h: screen.height, angle: screen.orientation?.angle ?? 0 },
        dpr: window.devicePixelRatio,
        source: this.stats.active,
      });
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      try {
        const m = JSON.parse(ev.data);
        if (m.k === "pong") {
          this.stats = { ...this.stats, rttMs: nowEpochMs() - m.t };
        } else {
          this.onServerMsg?.(m);
        }
      } catch { /* ignore */ }
    };
    ws.onclose = () => {
      this.stats = { ...this.stats, state: "closed" };
      this.ws = null;
      this.scheduleReconnect();
    };
    ws.onerror = () => {
      this.stats = { ...this.stats, state: "error" };
    };
  }

  private scheduleReconnect() {
    if (!this.wantOpen || this.reconnect) return;
    this.reconnect = window.setTimeout(() => {
      this.reconnect = null;
      this.openSocket();
    }, 1000);
  }

  private send(obj: unknown, force = false) {
    const ws = this.ws;
    if (!ws || ws.readyState !== 1) return;
    // Sensor data is only useful when fresh. If the socket is backed up, skip instead of queueing.
    if (!force && ws.bufferedAmount > 64 * 1024) return;
    ws.send(JSON.stringify(obj));
  }

  // ------------------------------------------------------------ orientation
  private emitOrientation(t: number, q: Quat, src: string) {
    this.latestQ = q;
    this.hasReading = true;
    this.count++;
    if (this.stats.active !== src) this.stats = { ...this.stats, active: src };
    this.send({ k: "o", s: this.seq++, t, q, src });
  }

  private startSensor() {
    const { source, hz } = this.opts;
    const w: any = window;
    const minGap = 1000 / hz - 1;

    const useDeviceOrientation = () => {
      const absolute = source === "abs" && "ondeviceorientationabsolute" in window;
      const evName = absolute ? "deviceorientationabsolute" : "deviceorientation";
      const handler = (e: DeviceOrientationEvent) => {
        if (e.alpha == null && e.beta == null) return;
        const t = toEpochMs(e.timeStamp);
        if (t - this.lastSent < minGap) return;
        this.lastSent = t;
        this.emitOrientation(
          t,
          eulerToQuat(e.alpha ?? 0, e.beta ?? 0, e.gamma ?? 0),
          absolute ? "deviceorientation(abs)" : "deviceorientation"
        );
      };
      window.addEventListener(evName, handler as EventListener);
      this.cleanup.push(() => window.removeEventListener(evName, handler as EventListener));
      this.stats = { ...this.stats, active: evName };
    };

    if (source === "dev") {
      useDeviceOrientation();
      return;
    }

    const Ctor = source === "abs" ? w.AbsoluteOrientationSensor : w.RelativeOrientationSensor;
    if (!Ctor) {
      this.stats = { ...this.stats, error: "Generic Sensor API missing, using DeviceOrientation" };
      useDeviceOrientation();
      return;
    }
    try {
      const s = new Ctor({ frequency: hz, referenceFrame: "device" });
      s.addEventListener("reading", () => {
        if (!s.quaternion) return;
        const t = toEpochMs(s.timestamp);
        this.emitOrientation(
          t,
          [s.quaternion[0], s.quaternion[1], s.quaternion[2], s.quaternion[3]],
          source === "abs" ? "AbsoluteOrientationSensor" : "RelativeOrientationSensor"
        );
      });
      s.addEventListener("error", (ev: any) => {
        this.stats = { ...this.stats, error: `${ev.error?.name ?? "Sensor error"}: falling back` };
        try { s.stop(); } catch { /* noop */ }
        this.sensor = null;
        if (this.wantOpen) useDeviceOrientation();
      });
      s.start();
      this.sensor = s;
    } catch (e) {
      this.stats = { ...this.stats, error: String(e) + " - falling back" };
      useDeviceOrientation();
    }
  }

  private stopSensor() {
    if (this.sensor) {
      try { this.sensor.stop(); } catch { /* noop */ }
      this.sensor = null;
    }
  }

  // --------------------------------------------------------- raw motion data
  private startMotion() {
    const minGap = 1000 / this.opts.hz - 1;
    const handler = (e: DeviceMotionEvent) => {
      const t = nowEpochMs();
      if (t - this.lastMotionSent < minGap) return;
      this.lastMotionSent = t;
      this.send({
        k: "m",
        t,
        // deg/s about device x (beta), y (gamma), z (alpha)
        rr: e.rotationRate ? [e.rotationRate.beta, e.rotationRate.gamma, e.rotationRate.alpha] : null,
        acc: e.acceleration ? [e.acceleration.x, e.acceleration.y, e.acceleration.z] : null,
        ag: e.accelerationIncludingGravity
          ? [e.accelerationIncludingGravity.x, e.accelerationIncludingGravity.y, e.accelerationIncludingGravity.z]
          : null,
        dt: e.interval,
      });
    };
    window.addEventListener("devicemotion", handler);
    this.cleanup.push(() => window.removeEventListener("devicemotion", handler));
  }
}
