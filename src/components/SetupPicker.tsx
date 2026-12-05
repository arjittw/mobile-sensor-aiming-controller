import { useCallback, useEffect, useState } from "react";
import { fetchConfigs, selectConfigs, type ConfigItem, type ConfigList } from "../lib/configs";

const selectCls =
  "w-full rounded-lg bg-zinc-900 px-3 py-2.5 text-sm text-zinc-100 ring-1 ring-zinc-800 outline-none focus:ring-emerald-500";

function Pick({
  label,
  items,
  value,
  onChange,
}: {
  label: string;
  items: ConfigItem[];
  value: string | null;
  onChange: (id: string) => void;
}) {
  const cur = items.find((i) => i.id === value);
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-zinc-400">{label}</span>
      <select className={selectCls} value={value ?? ""} onChange={(e) => onChange(e.target.value)} disabled={!items.length}>
        {!items.length && <option value="">No files found</option>}
        {items.map((i) => (
          <option key={i.id} value={i.id} disabled={!!i.error}>
            {i.name}
            {i.error ? " (invalid file)" : ""}
          </option>
        ))}
      </select>
      {cur?.summary && <span className="mt-1 block text-[11px] leading-snug text-zinc-500">{cur.summary}</span>}
      {cur?.notes && <span className="mt-0.5 block text-[11px] leading-snug text-zinc-600">{cur.notes}</span>}
      {items.filter((i) => i.error).map((i) => (
        <span key={i.id} className="mt-1 block text-[11px] leading-snug text-rose-300">
          {i.error}
        </span>
      ))}
    </label>
  );
}

/** Lists screens/markers from the PC's server/configs/ folder and activates the chosen pair. */
export default function SetupPicker({ server }: { server: string }) {
  const [list, setList] = useState<ConfigList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);

  const load = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      try {
        setList(await fetchConfigs(server, signal));
        setError(null);
      } catch (e: any) {
        if (e?.name === "AbortError") return;
        setList(null);
        setError(
          window.isSecureContext
            ? `Could not reach the PC server at ${server}. ${e?.message ?? ""}`
            : "Open this page from the Python server (https://<pc-ip>:8443) to load setups."
        );
      } finally {
        setLoading(false);
      }
    },
    [server]
  );

  // load on mount, and (debounced) whenever the server address changes
  useEffect(() => {
    const ctrl = new AbortController();
    const t = window.setTimeout(() => load(ctrl.signal), 400);
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  }, [load]);

  const choose = async (screen: string | null, marker: string | null) => {
    if (!list) return;
    const prev = list;
    setList({ ...list, active: { screen, marker } }); // optimistic
    setSaving(true);
    try {
      await selectConfigs(server, screen, marker);
      setError(null);
    } catch (e: any) {
      setList(prev);
      setError(e?.message ?? String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-3 rounded-xl bg-zinc-900/50 p-3 ring-1 ring-zinc-800">
      <div className="flex items-center justify-between">
        <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Setup</div>
        <div className="flex items-center gap-2">
          {saving && <span className="text-[11px] text-amber-300">saving…</span>}
          <button
            type="button"
            onClick={() => load()}
            disabled={loading}
            className="rounded-md bg-zinc-800 px-2.5 py-1 text-[11px] font-medium text-zinc-200 active:bg-zinc-700 disabled:opacity-50"
          >
            {loading ? "Loading…" : "↻ Refresh"}
          </button>
        </div>
      </div>

      {error && <div className="rounded-lg bg-rose-500/10 p-2 text-[11px] text-rose-200 ring-1 ring-rose-500/30">{error}</div>}

      {list && (
        <>
          <Pick label="Screen" items={list.screens} value={list.active.screen} onChange={(id) => choose(id, list.active.marker)} />
          <Pick label="Marker" items={list.markers} value={list.active.marker} onChange={(id) => choose(list.active.screen, id)} />
          <p className="text-[11px] leading-relaxed text-zinc-600">
            Files live in <span className="font-mono">server/configs/</span> on the PC. Edit or add JSON there, then tap Refresh.
          </p>
        </>
      )}
    </div>
  );
}
