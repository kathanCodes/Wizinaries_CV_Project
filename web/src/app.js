// Air Canvas browser demo: webcam -> MediaPipe HandLandmarker -> rule gestures (gestures.js)
// -> One Euro smoothing (filters.js) -> vector strokes (drawing.js). Nothing is uploaded.
import { Drawing, renderAll, renderStroke, strokeStyle } from "./drawing.js";
import { OneEuro2D } from "./filters.js";
import { classify, Debouncer, DRAW, ERASE, HOVER, NONE, PALM, PINCH } from "./gestures.js";

const TASKS_VERSION = "1.5.0";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}`;
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const CLEAR_HOLD_MS = 1000; // config.py GestureConfig.clear_hold_s
const DWELL_MS = 400; // config.py UIConfig.dwell_s
const DWELL_COOLDOWN_MS = 800;
const ERASER_SIZE = 52; // 2 x eraser_radius
const LABELS = { draw: "☝ draw", hover: "✌ hover", erase: "🤟 erase", palm: "🖐 clear…", fist: "✊ idle", pinch: "🤏 hover", none: "" };

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const ink = document.createElement("canvas");
const inkCtx = ink.getContext("2d");
const statusEl = $("status");
const gestureEl = $("gesture");
const fpsEl = $("fps");

const drawing = new Drawing();
const state = { color: "#ef4444", size: 8, eraser: false, board: false, cursor: null, mode: NONE };
let landmarker = null;
let running = false;

function setStatus(msg) {
  statusEl.textContent = msg;
}

function resize(w, h) {
  canvas.width = ink.width = w;
  canvas.height = ink.height = h;
  renderAll(inkCtx, drawing.strokes);
}

function redrawInk() {
  renderAll(inkCtx, drawing.strokes);
}

function extend(x, y) {
  const prev = drawing.add(x, y);
  if (!prev) return;
  const s = drawing.current;
  inkCtx.save();
  if (s.points.length === 1) renderStroke(inkCtx, s);
  else {
    strokeStyle(inkCtx, s);
    inkCtx.beginPath();
    inkCtx.moveTo(prev[0], prev[1]);
    inkCtx.lineTo(x, y);
    inkCtx.stroke();
  }
  inkCtx.restore();
}

function beginStroke(erase) {
  const er = erase || state.eraser;
  drawing.begin(state.color, er ? ERASER_SIZE : state.size, er);
}

// ---- toolbar -------------------------------------------------------------------------
function press(btn) {
  if (!btn || btn.disabled) return;
  if (btn.dataset.color) {
    state.color = btn.dataset.color;
    state.eraser = false;
    selectIn(".swatch", btn);
    $("eraser").setAttribute("aria-pressed", "false");
  } else if (btn.dataset.size) {
    state.size = Number(btn.dataset.size);
    selectIn(".size", btn);
  } else {
    actions[btn.id]?.();
  }
}

function selectIn(selector, btn) {
  for (const b of document.querySelectorAll(selector)) {
    b.classList.toggle("active", b === btn);
    b.setAttribute("aria-pressed", String(b === btn));
  }
}

const actions = {
  eraser() {
    state.eraser = !state.eraser;
    $("eraser").setAttribute("aria-pressed", String(state.eraser));
  },
  undo: () => drawing.undo() && redrawInk(),
  redo: () => drawing.redo() && redrawInk(),
  clear: () => drawing.clear() && redrawInk(),
  save() {
    const out = document.createElement("canvas");
    out.width = ink.width;
    out.height = ink.height;
    const o = out.getContext("2d");
    o.fillStyle = "#ffffff";
    o.fillRect(0, 0, out.width, out.height);
    o.drawImage(ink, 0, 0);
    const a = document.createElement("a");
    a.download = `air-canvas-${new Date().toISOString().replace(/[:.]/g, "-")}.png`;
    a.href = out.toDataURL("image/png");
    a.click();
  },
  view() {
    state.board = !state.board;
    $("view").setAttribute("aria-pressed", String(state.board));
  },
};

$("toolbar").addEventListener("click", (e) => press(e.target.closest("button")));

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches("input, textarea")) return;
  const k = e.key.toLowerCase();
  const swatches = document.querySelectorAll(".swatch");
  if (k >= "1" && k <= String(swatches.length)) press(swatches[Number(k) - 1]);
  else if ({ e: "eraser", z: "undo", y: "redo", c: "clear", s: "save", v: "view" }[k])
    press($({ e: "eraser", z: "undo", y: "redo", c: "clear", s: "save", v: "view" }[k]));
});

// ---- pointer fallback (mouse / touch / pen) ------------------------------------------
function canvasPoint(e) {
  const r = canvas.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * canvas.width, ((e.clientY - r.top) / r.height) * canvas.height];
}

canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  beginStroke(e.button === 2);
  extend(...canvasPoint(e));
});
canvas.addEventListener("pointermove", (e) => {
  if (!running) state.cursor = canvasPoint(e);
  if (drawing.drawing && e.buttons) extend(...canvasPoint(e));
});
canvas.addEventListener("pointerup", () => drawing.end());
canvas.addEventListener("pointerleave", () => {
  if (!running) state.cursor = null;
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());

// ---- hand tracking -------------------------------------------------------------------
const debouncer = new Debouncer(4);
const smoother = new OneEuro2D();
const dwell = { btn: null, since: 0, cooldownUntil: 0 };
let palmSince = null;
let lastVideoTime = -1;
const fps = { frames: 0, since: performance.now() };

function updateDwell(btn, now) {
  if (btn !== dwell.btn) {
    dwell.btn?.classList.remove("dwell");
    dwell.btn = btn;
    dwell.since = now;
  }
  if (!btn || now < dwell.cooldownUntil) return;
  const p = Math.min(1, (now - dwell.since) / DWELL_MS);
  btn.classList.add("dwell");
  btn.style.setProperty("--p", p.toFixed(3));
  if (p >= 1) {
    press(btn);
    btn.classList.remove("dwell");
    dwell.cooldownUntil = now + DWELL_COOLDOWN_MS;
    dwell.since = now + DWELL_COOLDOWN_MS;
  }
}

function toolbarButtonAt([x, y]) {
  const r = canvas.getBoundingClientRect();
  const el = document.elementFromPoint(r.left + (x / canvas.width) * r.width, r.top + (y / canvas.height) * r.height);
  return el?.closest("#toolbar button") ?? null;
}

function handleHand(lms, now) {
  if (!lms) {
    state.mode = debouncer.update(NONE);
    state.cursor = null;
    smoother.reset();
    drawing.end();
    palmSince = null;
    updateDwell(null, now);
    return;
  }
  const W = canvas.width;
  const H = canvas.height;
  // Display is mirrored like a selfie camera; distances (and so the gesture rules) are unaffected.
  const px = lms.map((p) => [(1 - p.x) * W, p.y * H]);
  const g = debouncer.update(classify(px));
  state.mode = g;
  const tip = smoother.filter(px[8], now / 1000);
  state.cursor = tip;

  const btn = g === HOVER || g === PINCH || g === DRAW ? toolbarButtonAt(tip) : null;
  updateDwell(g === DRAW ? null : btn, now);

  if (g === PALM) {
    drawing.end();
    palmSince ??= now;
    if (now - palmSince >= CLEAR_HOLD_MS) {
      actions.clear();
      palmSince = Infinity; // one clear per palm
    }
    return;
  }
  palmSince = null;

  if ((g === DRAW && !btn) || g === ERASE) {
    const erase = g === ERASE;
    if (!drawing.drawing || drawing.current.erase !== (erase || state.eraser)) beginStroke(erase);
    extend(...tip);
  } else {
    drawing.end();
  }
}

function drawCursor() {
  if (!state.cursor) return;
  const [x, y] = state.cursor;
  const erase = state.mode === ERASE || state.eraser;
  const r = erase ? ERASER_SIZE / 2 : Math.max(4, state.size / 2 + 2);
  ctx.save();
  ctx.lineWidth = 2;
  ctx.strokeStyle = erase ? "#ffffff" : state.color;
  ctx.setLineDash(state.mode === DRAW || erase ? [] : [4, 4]);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.restore();
}

function frame() {
  const now = performance.now();
  if (running && landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const res = landmarker.detectForVideo(video, now);
    handleHand(res.landmarks?.[0], now);
    fps.frames += 1;
  }
  if (now - fps.since > 1000) {
    fpsEl.textContent = running ? `${Math.round((fps.frames * 1000) / (now - fps.since))} fps` : "";
    fps.frames = 0;
    fps.since = now;
  }

  ctx.save();
  if (running && !state.board) {
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx.restore();
  ctx.drawImage(ink, 0, 0);
  drawCursor();
  const label = running ? (LABELS[state.mode] ?? "") : "";
  if (gestureEl.textContent !== label) gestureEl.textContent = label;
  requestAnimationFrame(frame);
}

async function start() {
  const btn = $("start");
  if (running) {
    for (const t of video.srcObject?.getTracks() ?? []) t.stop();
    video.srcObject = null;
    running = false;
    state.cursor = null;
    btn.textContent = "Start camera";
    setStatus("Camera off. Your drawing is kept.");
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("This browser has no camera API (a secure https:// page is required). Mouse drawing still works.");
    return;
  }
  btn.disabled = true;
  try {
    setStatus("Asking for camera permission…");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    if (!landmarker) {
      setStatus("Loading the hand-tracking model (about 8 MB, cached after the first visit)…");
      const { FilesetResolver, HandLandmarker } = await import(`${CDN}/vision_bundle.mjs`);
      const fileset = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);
      const opts = (delegate) => ({
        baseOptions: { modelAssetPath: MODEL, delegate },
        runningMode: "VIDEO",
        numHands: 1,
      });
      try {
        landmarker = await HandLandmarker.createFromOptions(fileset, opts("GPU"));
      } catch {
        landmarker = await HandLandmarker.createFromOptions(fileset, opts("CPU"));
      }
    }
    if (video.videoWidth && video.videoWidth !== canvas.width) resize(video.videoWidth, video.videoHeight);
    running = true;
    btn.textContent = "Stop camera";
    setStatus("Tracking. Raise your index finger to draw.");
  } catch (err) {
    for (const t of video.srcObject?.getTracks() ?? []) t.stop();
    video.srcObject = null;
    const denied = err?.name === "NotAllowedError";
    setStatus(denied ? "Camera permission was denied. Mouse drawing still works." : `Could not start: ${err?.message ?? err}`);
    console.error(err);
  } finally {
    btn.disabled = false;
  }
}

$("start").addEventListener("click", start);
resize(canvas.width, canvas.height);
requestAnimationFrame(frame);
window.__airCanvas = { drawing, state, handleHand }; // hooks for the smoke test
