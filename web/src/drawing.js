// Vector stroke model with undo/redo. DOM-free so it can be unit-tested in Node.
// A stroke is {color, size, erase, points: [[x, y], ...]}; "clear" is an undoable action.

export class Drawing {
  constructor() {
    this.strokes = [];
    this.undoStack = [];
    this.redoStack = [];
    this.current = null;
  }

  begin(color, size, erase = false) {
    this.end();
    this.current = { color, size, erase, points: [] };
  }

  add(x, y, minStep = 1.5) {
    if (!this.current) return null;
    const pts = this.current.points;
    const last = pts[pts.length - 1];
    if (last && Math.hypot(x - last[0], y - last[1]) < minStep) return null;
    pts.push([x, y]);
    if (pts.length === 1) this._commit({ type: "stroke", stroke: this.current });
    return last ?? [x, y];
  }

  end() {
    this.current = null;
  }

  get drawing() {
    return this.current !== null;
  }

  clear() {
    this.end();
    if (this.strokes.length === 0) return false;
    this._commit({ type: "clear", previous: this.strokes });
    return true;
  }

  undo() {
    this.end();
    const action = this.undoStack.pop();
    if (!action) return false;
    if (action.type === "stroke") this.strokes = this.strokes.slice(0, -1);
    else this.strokes = action.previous;
    this.redoStack.push(action);
    return true;
  }

  redo() {
    this.end();
    const action = this.redoStack.pop();
    if (!action) return false;
    this._apply(action);
    this.undoStack.push(action);
    return true;
  }

  _commit(action) {
    this._apply(action);
    this.undoStack.push(action);
    this.redoStack = [];
  }

  _apply(action) {
    if (action.type === "stroke") this.strokes = [...this.strokes, action.stroke];
    else this.strokes = [];
  }
}

export function strokeStyle(ctx, s) {
  ctx.globalCompositeOperation = s.erase ? "destination-out" : "source-over";
  ctx.strokeStyle = s.color;
  ctx.fillStyle = s.color;
  ctx.lineWidth = s.size;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

export function renderStroke(ctx, s) {
  const pts = s.points;
  if (pts.length === 0) return;
  strokeStyle(ctx, s);
  ctx.beginPath();
  if (pts.length === 1) {
    ctx.arc(pts[0][0], pts[0][1], s.size / 2, 0, 2 * Math.PI);
    ctx.fill();
    return;
  }
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.stroke();
}

export function renderAll(ctx, strokes) {
  ctx.save();
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  for (const s of strokes) renderStroke(ctx, s);
  ctx.restore();
}
