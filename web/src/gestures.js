// Rule-based gesture recognition: a line-by-line port of air_canvas/gestures/rules.py and
// gestures/debounce.py, with the same thresholds as air_canvas/config.py (GestureConfig).
// Landmarks are 21 [x, y] pairs in pixels. tests/parity.test.mjs checks the port against
// labels produced by the Python implementation.

export const DRAW = "draw";
export const HOVER = "hover";
export const ERASE = "erase";
export const PALM = "palm";
export const FIST = "fist";
export const PINCH = "pinch";
export const NONE = "none";

export const DEFAULTS = {
  fingerExtendRatio: 1.05,
  thumbExtendRatio: 0.95,
  pinchRatio: 0.3,
  pinchMinIndexReach: 1.15,
};

const WRIST = 0;
const FINGERS = [
  [5, 6, 7, 8], // index: MCP, PIP, DIP, TIP
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [17, 18, 19, 20],
];
const INDEX_MCP = 5;
const MIDDLE_MCP = 9;
const PINKY_MCP = 17;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => Math.hypot(v[0], v[1]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

export function palmSize(lm) {
  return norm(sub(lm[MIDDLE_MCP], lm[WRIST])) + 1e-6;
}

export function fingersUp(lm, cfg = DEFAULTS) {
  const w = lm[WRIST];
  const ps = palmSize(lm);
  const dTip = norm(sub(lm[4], lm[PINKY_MCP]));
  const dIp = norm(sub(lm[3], lm[PINKY_MCP]));
  let thumb = dTip / ps > cfg.thumbExtendRatio && dTip > dIp;
  const axis = sub(lm[PINKY_MCP], lm[INDEX_MCP]);
  thumb = thumb && dot(sub(lm[4], lm[INDEX_MCP]), axis) < 0.15 * dot(axis, axis);
  const up = [thumb];
  for (const [, pip, , tip] of FINGERS) {
    up.push(norm(sub(lm[tip], w)) > cfg.fingerExtendRatio * norm(sub(lm[pip], w)));
  }
  return up;
}

export function isPinch(lm, cfg = DEFAULTS) {
  const ps = palmSize(lm);
  const close = norm(sub(lm[4], lm[8])) / ps < cfg.pinchRatio;
  const reach = norm(sub(lm[8], lm[WRIST])) / ps > cfg.pinchMinIndexReach;
  return close && reach;
}

export function classify(lm, cfg = DEFAULTS) {
  if (isPinch(lm, cfg)) return PINCH;
  const [, i, m, r, p] = fingersUp(lm, cfg);
  if (i && m && r && p) return PALM;
  if (i && !m && !r && !p) return DRAW;
  if (i && m && !r && !p) return HOVER;
  if (i && m && r && !p) return ERASE;
  if (!(i || m || r || p)) return FIST;
  return NONE;
}

/** Only switch the stable label after the same raw label was seen `n` frames in a row. */
export class Debouncer {
  constructor(n = 4, initial = NONE) {
    this.n = Math.max(1, n);
    this.stable = initial;
    this.candidate = initial;
    this.count = 0;
  }

  update(label) {
    if (label === this.stable) {
      this.candidate = label;
      this.count = 0;
      return this.stable;
    }
    if (label === this.candidate) this.count += 1;
    else {
      this.candidate = label;
      this.count = 1;
    }
    if (this.count >= this.n) {
      this.stable = label;
      this.count = 0;
    }
    return this.stable;
  }
}
