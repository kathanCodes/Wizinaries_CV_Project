import assert from "node:assert/strict";
import { test } from "node:test";
import { Drawing } from "../src/drawing.js";

test("strokes commit on first point and skip sub-step jitter", () => {
  const d = new Drawing();
  d.begin("#f00", 8);
  assert.equal(d.strokes.length, 0);
  d.add(10, 10);
  d.add(10.5, 10.2); // below minStep
  d.add(20, 10);
  d.end();
  assert.equal(d.strokes.length, 1);
  assert.deepEqual(d.strokes[0].points, [
    [10, 10],
    [20, 10],
  ]);
});

test("undo / redo strokes and clear", () => {
  const d = new Drawing();
  for (const y of [0, 50]) {
    d.begin("#000", 4);
    d.add(0, y);
    d.add(30, y);
  }
  assert.equal(d.strokes.length, 2);
  assert.ok(d.clear());
  assert.equal(d.strokes.length, 0);
  assert.equal(d.clear(), false, "clearing an empty canvas is not an action");
  assert.ok(d.undo());
  assert.equal(d.strokes.length, 2, "undo brings the cleared strokes back");
  assert.ok(d.undo());
  assert.equal(d.strokes.length, 1);
  assert.ok(d.redo());
  assert.equal(d.strokes.length, 2);
  d.begin("#000", 4);
  d.add(5, 5);
  assert.equal(d.redo(), false, "a new stroke drops the redo history");
});
