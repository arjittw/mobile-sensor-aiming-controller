import { useEffect, useRef } from "react";
import type { Quat } from "../lib/sensors";

/** Device->earth quaternion to a CSS matrix3d (earth: x east, y north, z up; css: x right, y down, z to viewer). */
function quatToCss([x, y, z, w]: Quat): string {
  // R = device -> earth rotation
  const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - z * w), r02 = 2 * (x * z + y * w);
  const r10 = 2 * (x * y + z * w), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - x * w);
  const r20 = 2 * (x * z - y * w), r21 = 2 * (y * z + x * w), r22 = 1 - 2 * (x * x + y * y);
  // M = V * R * D  with V: earth->css (view from the south), D = diag(1,-1,1): css-local -> device
  const m = [
    [r00, -r01, r02],
    [-r20, r21, -r22],
    [-r10, r11, -r12],
  ];
  // column-major for matrix3d
  return `matrix3d(${m[0][0]},${m[1][0]},${m[2][0]},0,${m[0][1]},${m[1][1]},${m[2][1]},0,${m[0][2]},${m[1][2]},${m[2][2]},0,0,0,0,1)`;
}

export default function PhoneModel({ getQuat }: { getQuat: () => Quat }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      if (ref.current) ref.current.style.transform = `rotateX(-35deg) ${quatToCss(getQuat())}`;
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [getQuat]);

  return (
    <div className="flex h-44 w-full items-center justify-center" style={{ perspective: 600 }}>
      <div ref={ref} className="relative h-[130px] w-[64px]" style={{ transformStyle: "preserve-3d" }}>
        {/* screen side */}
        <div
          className="absolute inset-0 rounded-[10px] border border-emerald-400/70 bg-gradient-to-b from-emerald-500/30 to-emerald-900/40"
          style={{ transform: "translateZ(3px)", backfaceVisibility: "hidden" }}
        >
          <div className="mx-auto mt-1.5 h-1 w-6 rounded-full bg-emerald-300/70" />
          <div className="absolute inset-x-0 bottom-2 text-center text-[8px] font-semibold tracking-widest text-emerald-200/80">
            SCREEN
          </div>
        </div>
        {/* back side with camera + aim axis */}
        <div
          className="absolute inset-0 rounded-[10px] border border-sky-400/70 bg-gradient-to-b from-sky-500/30 to-slate-900/60"
          style={{ transform: "rotateY(180deg) translateZ(3px)", backfaceVisibility: "hidden" }}
        >
          <div className="absolute left-2 top-2 h-5 w-5 rounded-full border border-sky-200/80 bg-sky-950">
            <div className="m-auto mt-1 h-2.5 w-2.5 rounded-full bg-sky-300/80" />
          </div>
          <div className="absolute inset-x-0 bottom-2 text-center text-[8px] font-semibold tracking-widest text-sky-200/80">
            CAMERA
          </div>
        </div>
        {/* aim ray: leaves through the back (-Z of the device) */}
        <div
          className="absolute left-[19px] top-[16px] h-[2px] w-[2px] bg-rose-400"
          style={{ transform: "translateZ(-4px) scale(1)", transformStyle: "preserve-3d" }}
        >
          <div
            className="absolute left-0 top-0 h-[2px] w-[60px] origin-left bg-rose-400 shadow-[0_0_8px_2px_rgba(251,113,133,.8)]"
            style={{ transform: "rotateY(90deg)" }}
          />
        </div>
      </div>
    </div>
  );
}
