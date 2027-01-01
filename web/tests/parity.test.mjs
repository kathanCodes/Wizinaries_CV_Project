// Parity of the browser port with the Python implementation (fixtures from make_fixtures.py).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { classify, Debouncer, DRAW, HOVER, NONE } from "../src/gestures.js";
import { OneEuro1D } from "../src/filters.js";

const fx = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url)));

test("gesture rules match Python on every fixture", () => {
  const mismatches = fx.gestures.filter((s) => classify(s.lm) !== s.label);
  assert.equal(mismatches.length, 0, `${mismatches.length} of ${fx.gestures.length} differ`);
  assert.ok(new Set(fx.gestures.map((s) => s.label)).size >= 5, "fixtures cover the gesture classes");
});

test("One Euro filter matches Python to 1e-9", () => {
  const f = new OneEuro1D(1.2, 0.015, 1.0);
  fx.oneeuro.x.forEach((x, i) => {
    assert.ok(Math.abs(f.filter(x, fx.oneeuro.t[i]) - fx.oneeuro.y[i]) < 1e-9, `sample ${i}`);
  });
});

test("debouncer needs n identical frames to switch", () => {
  const d = new Debouncer(3, NONE);
  assert.equal(d.update(DRAW), NONE);
  assert.equal(d.update(DRAW), NONE);
  assert.equal(d.update(DRAW), DRAW);
  assert.equal(d.update(HOVER), DRAW); // a single different frame does not switch
  assert.equal(d.update(DRAW), DRAW);
});
