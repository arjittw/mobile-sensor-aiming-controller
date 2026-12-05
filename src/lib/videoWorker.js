// Runs inside a Web Worker (loaded through a Blob URL, see video.ts).
// Owns its own WebSocket so JPEG encoding / sending never blocks the sensor stream
// that lives on the main thread.
//
// Wire format of every binary message (big-endian):
//   [uint32 headerLength][header JSON utf-8][JPEG bytes]
// header = { id, t, w, h, a, q }   t = capture time, epoch ms (phone clock, same clock as sensors)

let ws = null;
let url = "";
let wantOpen = false;
let reconnectTimer = null;

let canvas = null;
let ctx = null;
let quality = 0.6;
let hello = null; // camera identity, sent as a text message every time the socket opens
let maxBuffered = 256 * 1024; // drop frames when the socket backlog is bigger than this
let busy = false;
let frameId = 0;

let sent = 0;
let dropped = 0;
let bytes = 0;
let lastEncodeMs = 0;

const enc = new TextEncoder();

function post(msg) {
  self.postMessage(msg);
}

function connect() {
  if (!wantOpen) return;
  try {
    ws = new WebSocket(url);
  } catch (e) {
    post({ type: "status", state: "error", detail: String(e) });
    scheduleReconnect();
    return;
  }
  ws.binaryType = "arraybuffer";
  post({ type: "status", state: "connecting" });
  ws.onopen = () => {
    post({ type: "status", state: "open" });
    if (hello) ws.send(JSON.stringify(hello));
  };
  ws.onclose = () => {
    post({ type: "status", state: "closed" });
    ws = null;
    scheduleReconnect();
  };
  ws.onerror = () => post({ type: "status", state: "error" });
}

function scheduleReconnect() {
  if (!wantOpen || reconnectTimer) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, 1000);
}

async function handleFrame(m) {
  const bmp = m.bitmap;
  if (busy || !ws || ws.readyState !== 1 || ws.bufferedAmount > maxBuffered) {
    bmp.close();
    dropped++;
    return;
  }
  busy = true;
  const started = performance.now();
  try {
    if (!canvas || canvas.width !== bmp.width || canvas.height !== bmp.height) {
      canvas = new OffscreenCanvas(bmp.width, bmp.height);
      ctx = canvas.getContext("2d", { alpha: false });
    }
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    const blob = await canvas.convertToBlob({ type: "image/jpeg", quality });
    const jpeg = new Uint8Array(await blob.arrayBuffer());
    const header = enc.encode(
      JSON.stringify({ id: frameId++, t: m.t, w: canvas.width, h: canvas.height, a: m.angle })
    );
    const out = new Uint8Array(4 + header.length + jpeg.length);
    new DataView(out.buffer).setUint32(0, header.length, false);
    out.set(header, 4);
    out.set(jpeg, 4 + header.length);
    if (ws && ws.readyState === 1) {
      ws.send(out.buffer);
      sent++;
      bytes += out.length;
    }
  } catch (e) {
    post({ type: "status", state: "error", detail: String(e) });
  } finally {
    lastEncodeMs = performance.now() - started;
    busy = false;
  }
}

setInterval(() => {
  post({
    type: "stats",
    sent,
    dropped,
    bytes,
    encodeMs: lastEncodeMs,
    buffered: ws ? ws.bufferedAmount : 0,
  });
  sent = 0;
  dropped = 0;
  bytes = 0;
}, 1000);

self.onmessage = (e) => {
  const m = e.data;
  switch (m.type) {
    case "open":
      url = m.url;
      quality = m.quality;
      hello = m.hello || null;
      wantOpen = true;
      if (ws) {
        try { ws.close(); } catch (_) { /* noop */ }
      } else {
        connect();
      }
      break;
    case "config":
      if (typeof m.quality === "number") quality = m.quality;
      break;
    case "close":
      wantOpen = false;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      reconnectTimer = null;
      if (ws) {
        try { ws.close(); } catch (_) { /* noop */ }
        ws = null;
      }
      break;
    case "frame":
      handleFrame(m);
      break;
  }
};
