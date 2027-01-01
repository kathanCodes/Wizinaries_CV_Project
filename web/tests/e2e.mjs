// End-to-end smoke test in headless Chromium with a fake camera. Needs network access to
// cdn.jsdelivr.net / storage.googleapis.com (the MediaPipe runtime and model).
// Run from web/:  npm run e2e        (local server with the vercel.json headers)
//          E2E_URL=https://… npm run e2e   (an existing deployment)
import { spawn } from "node:child_process";
import assert from "node:assert/strict";
import fs from "node:fs";
import { chromium } from "playwright";

const PORT = 8765;
const BASE = process.env.E2E_URL ?? `http://127.0.0.1:${PORT}/`;
const shot = process.argv[2] ?? "e2e.png";
const fx = JSON.parse(fs.readFileSync(new URL("./fixtures.json", import.meta.url))).gestures;
const lmOf = (label) => fx.find((f) => f.label === label).lm;

const server = process.env.E2E_URL ? null : spawn("python3", ["scripts/serve.py", String(PORT)], { stdio: "ignore" });
const browser = await chromium.launch({ args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"] });
try {
  for (let i = 0; i < 50; i++) {
    try {
      if ((await fetch(BASE)).ok) break;
    } catch {}
    await new Promise((r) => setTimeout(r, 100));
  }
  const page = await browser.newPage({ viewport: { width: 1100, height: 1000 } });
  const errors = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.context().grantPermissions(["camera"]);
  await page.goto(BASE);
  const count = () => page.evaluate(() => window.__airCanvas.drawing.strokes.length);

  // 1. Mouse drawing and keyboard undo / redo.
  const box = await page.locator("#canvas").boundingBox();
  await page.mouse.move(box.x + 100, box.y + 300);
  await page.mouse.down();
  for (let i = 0; i < 20; i++) await page.mouse.move(box.x + 100 + i * 15, box.y + 300 + Math.sin(i / 3) * 40);
  await page.mouse.up();
  assert.equal(await count(), 1, "mouse stroke");
  await page.keyboard.press("z");
  assert.equal(await count(), 0, "undo");
  await page.keyboard.press("y");
  assert.equal(await count(), 1, "redo");

  // 2. Camera start loads the MediaPipe runtime and model under the production CSP.
  await page.click("#start");
  await page.waitForFunction(() => /Tracking|Could not|denied/.test(document.getElementById("status").textContent), null, {
    timeout: 90_000,
  });
  assert.match(await page.textContent("#status"), /Tracking/);

  // 3. Landmarks through the tracker's code path: draw, dwell-select a colour, palm clear.
  const result = await page.evaluate(
    ([draw, hover, palm]) => {
      const { handleHand, drawing, state } = window.__airCanvas;
      const c = document.getElementById("canvas");
      const r = c.getBoundingClientRect();
      const norm = (lm, dx = 0, dy = 0) => lm.map(([x, y]) => ({ x: 1 - (x + dx) / c.width, y: (y + dy) / c.height }));
      let t = performance.now() + 1000;
      for (let k = 0; k < 30; k++) handleHand(norm(draw, 4 * k, 2 * k), (t += 33));
      handleHand(undefined, (t += 33));
      const drawn = drawing.strokes.length;
      const b = document.querySelector('.swatch[data-color="#3b82f6"]').getBoundingClientRect();
      const tx = ((b.x + b.width / 2 - r.left) / r.width) * c.width;
      const ty = ((b.y + b.height / 2 - r.top) / r.height) * c.height;
      t += 2000;
      for (let k = 0; k < 20; k++) handleHand(norm(hover, tx - hover[8][0], ty - hover[8][1]), (t += 40));
      const color = state.color;
      t += 2000;
      for (let k = 0; k < 40; k++) handleHand(norm(palm), (t += 40));
      return { drawn, color, afterPalm: drawing.strokes.length };
    },
    [lmOf("draw"), lmOf("hover"), lmOf("palm")],
  );
  assert.equal(result.drawn, 2, "hand stroke");
  assert.equal(result.color, "#3b82f6", "dwell selects the blue swatch");
  assert.equal(result.afterPalm, 0, "held palm clears");
  await page.keyboard.press("z");
  assert.equal(await count(), 2, "undo restores the cleared strokes");
  await page.screenshot({ path: shot });
  assert.deepEqual(errors, [], "no console errors");
  console.log("e2e: all checks passed");
} finally {
  await browser.close();
  server?.kill();
}
