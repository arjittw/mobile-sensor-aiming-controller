// Client for the PC's chessboard calibration (server/calibration.py).
// The phone only streams video + shows progress; detection, shot selection and the OpenCV maths run on the PC.
import { httpBase } from "./configs";

export type GateName = "found" | "size" | "exposure" | "sharp" | "steady" | "new";

export interface LiveState {
  found: boolean;
  ok: boolean;
  gates: Partial<Record<GateName, boolean>>;
  quad?: [number, number][]; // board outline, 0..1 of the frame
  corners?: [number, number][]; // all inner corners, 0..1 of the frame
  sharp?: number;
  speed?: number;
  tilt?: number;
}

export interface ProfileSummary {
  key: string;
  name?: string;
  zoom?: number;
  rms?: number;
  rating?: string;
  views?: number;
  image_size?: [number, number];
  date?: string;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface CalResult {
  ok: boolean;
  error?: string;
  saved?: boolean;
  rms?: number;
  rating?: "excellent" | "good" | "fair" | "poor";
  model?: string;
  views_total?: number;
  views_used?: number;
  views_dropped?: { index: number; err: number }[];
  fx?: number;
  fy?: number;
  cx?: number;
  cy?: number;
  dist?: number[];
  image_size?: [number, number];
  hfov_deg?: number;
  warnings?: string[];
  tilted_views?: number;
  profile_key?: string;
  profile_file?: string;
}

export interface CalStatus {
  phase: "idle" | "collecting" | "computing" | "done" | "error";
  video: { connected: boolean; age_s: number | null };
  camera: { key: string; name?: string; zoom?: number } | null;
  existing: ProfileSummary | null;
  session?: number;
  target?: number;
  count?: number;
  min_to_finish?: number;
  message?: string;
  hint?: string;
  board?: { id: string; name: string; cols: number; rows: number; square_mm: number };
  size?: [number, number] | null;
  live?: LiveState;
  live_seq?: number;
  accepted_seq?: number;
  events?: { kind: string; n?: number; text: string }[];
  rejects?: Record<string, number>;
  coverage?: number[]; // 3x3, 0..1
  tilted?: number;
  result?: CalResult | null;
}

/** Same slug the server uses for the profile file name (profiles.camera_key). */
export function cameraKey(label: string, zoom = 1): string {
  const slug = (label || "camera").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "camera";
  return slug + (Math.abs(zoom - 1) > 1e-3 ? `_z${Number(zoom.toPrecision(6))}` : "");
}

async function call(server: string, path: string, init?: RequestInit, signal?: AbortSignal) {
  const res = await fetch(`${httpBase(server)}/api/calibration/${path}`, { cache: "no-store", signal, ...init });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data?.error ?? `Server answered ${res.status}`);
  return data;
}

const post = (body?: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body ?? {}),
});

export const calStatus = (server: string, signal?: AbortSignal): Promise<CalStatus> => call(server, "status", undefined, signal);
export const calStart = (server: string, board: string, target: number): Promise<CalStatus> => call(server, "start", post({ board, target }));
export const calFinish = (server: string) => call(server, "finish", post());
export const calCancel = (server: string) => call(server, "cancel", post());
export const calProfiles = async (server: string): Promise<ProfileSummary[]> => (await call(server, "profiles")).profiles ?? [];
export const calShotUrl = (server: string, i: number, session: number) => `${httpBase(server)}/api/calibration/shot/${i}.jpg?s=${session}`;
