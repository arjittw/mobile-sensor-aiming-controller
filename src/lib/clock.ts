// Everything the phone sends is stamped with ONE clock: epoch milliseconds (with sub-ms precision)
// from the phone. Sensor samples and video frames share it, so the PC can look up
// "what was the orientation at the exact moment this video frame was captured".

export function nowEpochMs(): number {
  return performance.timeOrigin + performance.now();
}

/** Convert a DOMHighResTimeStamp (relative to timeOrigin) to epoch ms, with a sanity check. */
export function toEpochMs(highRes: number | undefined | null): number {
  const now = nowEpochMs();
  if (typeof highRes !== "number" || !isFinite(highRes)) return now;
  const e = performance.timeOrigin + highRes;
  // If the browser used a different time base, fall back to "now".
  return Math.abs(e - now) < 2000 ? e : now;
}
