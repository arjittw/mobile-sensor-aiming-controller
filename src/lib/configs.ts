// Screen + marker setups live as JSON files on the PC (server/configs/). The phone only lists and selects them.

export interface ConfigItem {
  id: string;
  name: string;
  summary?: string;
  notes?: string;
  type?: "aruco" | "chessboard";
  error?: string; // file exists but is invalid
}

export interface ConfigList {
  screens: ConfigItem[];
  markers: ConfigItem[];
  active: { screen: string | null; marker: string | null };
}

export function httpBase(server: string) {
  return `https://${server.trim().replace(/^(wss?|https?):\/\//, "").replace(/\/$/, "")}`;
}

async function readJson(res: Response) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data?.error ?? `Server answered ${res.status}`);
  return data;
}

export async function fetchConfigs(server: string, signal?: AbortSignal): Promise<ConfigList> {
  return readJson(await fetch(`${httpBase(server)}/api/configs`, { signal, cache: "no-store" }));
}

export async function selectConfigs(server: string, screen: string | null, marker: string | null) {
  return readJson(
    await fetch(`${httpBase(server)}/api/configs/active`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ screen, marker }),
    })
  );
}
