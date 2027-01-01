"""Write web/tests/fixtures.json: landmarks + Python rule labels, and a One Euro trace.

Run from the repository root:  python web/tests/make_fixtures.py
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from air_canvas.config import FilterConfig, GestureConfig
from air_canvas.gestures import rules
from air_canvas.gestures.collect_data import synthesize
from air_canvas.gestures.train import load_dataset
from air_canvas.tracking import OneEuro1D

with tempfile.TemporaryDirectory() as tmp:
    path = synthesize(600, Path(tmp) / "g.csv", variation=1.1, noise=0.05, seed=3)
    lm, _, hand = load_dataset([path])

cfg = GestureConfig()
anchor = np.array([320.0, 360.0])  # wrist position on the 640x480 canvas
samples = []
for landmarks, h in zip(lm, hand, strict=True):
    # load_dataset returns pixel landmarks; move each wrist to the same canvas point.
    px = landmarks[:, :2] - landmarks[0, :2] + anchor
    samples.append({"lm": np.round(px, 3).tolist(), "label": rules.classify(np.round(px, 3), cfg, h)})

f = FilterConfig()
rng = np.random.default_rng(0)
ts = np.arange(90) / 30.0
xs = 300 + 80 * np.sin(2 * np.pi * 0.5 * ts) + rng.normal(0, 2, ts.size)
one = OneEuro1D(f.oneeuro_min_cutoff, f.oneeuro_beta, f.oneeuro_d_cutoff)
trace = {"t": ts.tolist(), "x": xs.tolist(), "y": [one(float(x), float(t)) for x, t in zip(xs, ts, strict=True)]}

out = Path(__file__).with_name("fixtures.json")
out.write_text(json.dumps({"gestures": samples, "oneeuro": trace}))
counts = {k: sum(s["label"] == k for s in samples) for k in sorted({s["label"] for s in samples})}
print(f"wrote {out}: {len(samples)} landmark sets {counts}")
