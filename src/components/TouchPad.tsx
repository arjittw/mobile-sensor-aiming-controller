import { useEffect, useRef, useState } from "react";
import type { MouseInput } from "../lib/sensors";

export interface PadMsg {
  e: "down" | "move" | "up" | "tap";
  /** stick vector, -1..1 (right / down positive), relative to where the finger first touched */
  x: number;
  y: number;
  /** drag delta since the last event, CSS px */
  dx: number;
  dy: number;
}

const RADIUS = 56; // px of finger travel = full stick deflection
const TAP_MS = 250;
const TAP_PX = 12;
const SEND_GAP = 16; // ms, ~60 Hz max
const KEEPALIVE = 120; // ms, resend the held stick so the PC can detect a lost "up"
const KEY_THRESHOLD = 0.35; // must match server/game_hub.py

/**
 * In stick mode, the touchpad behaves like a floating thumbstick:
 *  - tap  -> {e:"tap"}
 *  - drag -> {e:"move", x, y, dx, dy}  (x,y = stick vector, dx,dy = raw drag delta)
 * In mouse mode, its zones instead handle clicks, scrolling, and text entry.
 */
type TouchZone = "stick" | "right-click" | "left-click" | "scroll" | "text";

export default function TouchPad({
  onPad,
  onMouseInput,
  game,
  mouseMode,
}: {
  onPad: (m: PadMsg) => void;
  onMouseInput: (m: MouseInput) => void;
  game: boolean;
  mouseMode: boolean;
}) {
  const el = useRef<HTMLDivElement>(null);
  const st = useRef({
    id: -1,
    ox: 0,
    oy: 0,
    lx: 0,
    ly: 0,
    t0: 0,
    far: 0,
    lastSend: 0,
    vx: 0,
    vy: 0,
    keep: 0 as number,
    zone: "stick" as TouchZone,
  });
  const [knob, setKnob] = useState<{ ox: number; oy: number; px: number; py: number; vx: number; vy: number } | null>(null);
  const [inputText, setInputText] = useState("");
  const inputTextRef = useRef("");

  useEffect(() => () => window.clearInterval(st.current.keep), []);

  const rel = (e: React.PointerEvent) => {
    const r = el.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  const down = (e: React.PointerEvent) => {
    const s = st.current;
    if (s.id !== -1) return;
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    const p = rel(e);
    const r = el.current!.getBoundingClientRect();
    const zone: TouchZone = !mouseMode
      ? "stick"
      : p.y >= r.height * 0.8
      ? "text"
        : p.x < r.width * 0.2
          ? "right-click"
          : p.x >= r.width * 0.8
            ? "scroll"
            : "left-click";
    Object.assign(s, {
      id: e.pointerId,
      ox: p.x,
      oy: p.y,
      lx: p.x,
      ly: p.y,
      t0: performance.now(),
      far: 0,
      vx: 0,
      vy: 0,
      lastSend: 0,
      zone,
    });
    window.clearInterval(s.keep);
    if (zone === "right-click" || zone === "left-click") {
      onMouseInput({ action: "button", button: zone === "right-click" ? "right" : "left", down: true });
    }
    if (zone !== "stick") return;

    setKnob({ ox: p.x, oy: p.y, px: p.x, py: p.y, vx: 0, vy: 0 });
    onPad({ e: "down", x: 0, y: 0, dx: 0, dy: 0 });
    s.keep = window.setInterval(() => {
      if (s.id !== -1 && (s.vx || s.vy)) onPad({ e: "move", x: s.vx, y: s.vy, dx: 0, dy: 0 });
    }, KEEPALIVE);
  };

  const move = (e: React.PointerEvent) => {
    const s = st.current;
    if (e.pointerId !== s.id) return;
    const p = rel(e);
    if (s.zone !== "stick") {
      const dy = p.y - s.ly;
      s.far = Math.max(s.far, Math.hypot(p.x - s.ox, p.y - s.oy));
      s.lx = p.x;
      s.ly = p.y;
      if (s.zone === "scroll" && dy !== 0) onMouseInput({ action: "scroll", dy });
      return;
    }

    let vx = (p.x - s.ox) / RADIUS;
    let vy = (p.y - s.oy) / RADIUS;
    const m = Math.hypot(vx, vy);
    if (m > 1) {
      vx /= m;
      vy /= m;
    }
    s.far = Math.max(s.far, Math.hypot(p.x - s.ox, p.y - s.oy));
    const dx = p.x - s.lx;
    const dy = p.y - s.ly;
    s.lx = p.x;
    s.ly = p.y;
    s.vx = vx;
    s.vy = vy;
    setKnob({ ox: s.ox, oy: s.oy, px: p.x, py: p.y, vx, vy });
    const now = performance.now();
    if (now - s.lastSend >= SEND_GAP) {
      s.lastSend = now;
      onPad({ e: "move", x: vx, y: vy, dx, dy });
    }
  };

  const up = (e: React.PointerEvent) => {
    const s = st.current;
    if (e.pointerId !== s.id) return;
    const wasTap = performance.now() - s.t0 < TAP_MS && s.far < TAP_PX && e.type === "pointerup";
    const zone = s.zone;
    s.id = -1;
    s.vx = s.vy = 0;
    window.clearInterval(s.keep);
    setKnob(null);
    if (zone === "right-click" || zone === "left-click") {
      onMouseInput({ action: "button", button: zone === "right-click" ? "right" : "left", down: false });
    }
    if (zone !== "stick") return;

    onPad({ e: "up", x: 0, y: 0, dx: 0, dy: 0 });
    if (wasTap) {
      onPad({ e: "tap", x: 0, y: 0, dx: 0, dy: 0 });
      navigator.vibrate?.(8);
    }
  };

  const on = (cond: boolean) => (cond ? "text-emerald-300" : "text-zinc-700");
  const vx = knob?.vx ?? 0;
  const vy = knob?.vy ?? 0;
  const editText = (value: string) => {
    const previous = inputTextRef.current;
    let commonPrefix = 0;
    while (
      commonPrefix < previous.length &&
      commonPrefix < value.length &&
      previous[commonPrefix] === value[commonPrefix]
    ) {
      commonPrefix++;
    }

    const backspaces = previous.length - commonPrefix;
    const typed = value.slice(commonPrefix);
    if (backspaces) onMouseInput({ action: "backspace", count: backspaces });
    if (typed) onMouseInput({ action: "type", text: typed });
    inputTextRef.current = value;
    setInputText(value);
  };

  return (
    <div className="col-span-2">
      <div className="mb-1 flex items-center justify-between px-1 text-[10px] uppercase tracking-wider text-zinc-500">
        <span>Touchpad</span>
        <span className={mouseMode ? "text-emerald-300" : game ? "text-sky-300" : "text-zinc-500"}>
          {mouseMode ? "Mouse controls" : game ? "→ spaceship (game open)" : "→ arrow keys"}
        </span>
      </div>
      <div
        ref={el}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
        onContextMenu={(e) => e.preventDefault()}
        className="relative h-44 touch-none select-none overflow-hidden rounded-3xl bg-zinc-900 ring-1 ring-zinc-700"
      >
        {mouseMode ? (
          <div className="pointer-events-none absolute inset-0 text-center text-[8px] font-semibold uppercase tracking-wide text-zinc-400">
            <span className="absolute inset-y-0 left-[20%] border-l border-dashed border-zinc-700" />
            <span className="absolute inset-y-0 right-[20%] border-l border-dashed border-zinc-700" />
            <span className="absolute inset-x-0 bottom-[20%] border-t border-dashed border-zinc-700" />
            <span className="absolute left-0 top-[35%] w-[20%]">Right click</span>
            <span className="absolute left-[20%] top-[35%] w-[60%]">Left click</span>
            <span className="absolute right-0 top-[35%] w-[20%]">Scroll</span>
            <input
              aria-label="Type text to send to the PC"
              className="pointer-events-auto absolute inset-x-2 bottom-1 h-7 rounded-lg bg-zinc-800 px-2 text-left text-xs normal-case tracking-normal text-zinc-100 outline-none placeholder:text-zinc-500 focus:ring-1 focus:ring-emerald-500"
              onChange={(e) => editText(e.target.value)}
              onPointerDown={(e) => e.stopPropagation()}
              placeholder="Type to PC"
              value={inputText}
            />
          </div>
        ) : (
          <>
            <div className="pointer-events-none absolute inset-0 grid place-items-center text-2xl font-bold">
              <span className={`absolute top-3 ${on(vy < -KEY_THRESHOLD)}`}>▲</span>
              <span className={`absolute bottom-3 ${on(vy > KEY_THRESHOLD)}`}>▼</span>
              <span className={`absolute left-4 ${on(vx < -KEY_THRESHOLD)}`}>◀</span>
              <span className={`absolute right-4 ${on(vx > KEY_THRESHOLD)}`}>▶</span>
            </div>
            {!knob && (
              <div className="pointer-events-none absolute inset-0 grid place-items-center px-10 text-center text-xs leading-relaxed text-zinc-500">
                drag = stick
                <br />
                tap = {game ? "dash" : "—"}
              </div>
            )}
          </>
        )}
        {!mouseMode && knob && (
          <>
            <div
              className="pointer-events-none absolute rounded-full border-2 border-zinc-600"
              style={{ width: RADIUS * 2, height: RADIUS * 2, left: knob.ox - RADIUS, top: knob.oy - RADIUS }}
            />
            <div
              className="pointer-events-none absolute h-12 w-12 rounded-full bg-emerald-400/80 shadow-lg shadow-emerald-500/30"
              style={{ left: knob.ox + vx * RADIUS - 24, top: knob.oy + vy * RADIUS - 24 }}
            />
          </>
        )}
      </div>
    </div>
  );
}
