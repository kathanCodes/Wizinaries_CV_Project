"""Reproducible evaluation of the Air Canvas vision pipeline on recorded videos.

    python record.py --synthetic        # (once) synthetic benchmark with exact ground truth
    python evaluate.py                  # all experiments -> results/*.csv, results/*.png, results/summary.md
    python evaluate.py --only synth_normal real_normal --skip-gestures

Recordings are discovered in data/eval/ as <stem>.csv + <stem>.mp4 (+ optional <stem>_marker.mp4
used for the colour tracker). Reference fingertip = ground truth when the CSV has gt_x/gt_y
(synthetic), otherwise MediaPipe run on the same video (real recordings).

Experiments
 1 performance   per-stage latency + FPS per tracker
 2 jitter        RMS deviation of the fingertip while held still, per filter
 3 lag           delay each filter adds on a moving fingertip (vs the unfiltered signal)
 4 accuracy      colour / skin (and MediaPipe) fingertip error vs reference, detection rate
 5 optical flow  FPS vs error for --detect-every 1, 2, 3, 5
 6 gestures      rules vs MLP vs SVM vs kNN (landmark dataset) + per-frame gesture accuracy on video
 7 robustness    normal / lowlight / cluttered x CLAHE off/on
"""

from __future__ import annotations

import argparse
import copy
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from air_canvas.canvas import Canvas
from air_canvas.config import DATA_DIR, DRAW, RESULTS_DIR, Config
from air_canvas.pipeline import VisionPipeline
from air_canvas.sources import VideoSource
from air_canvas.tracking import FILTERS, make_filter
from air_canvas.ui import Toolbar

EVAL_DIR = DATA_DIR / "eval"
TRACKERS = ("mediapipe", "color", "skin")
ROBUST_TRACKERS = TRACKERS + ("skin_bgsub",)  # skin + MOG2 background subtraction
STAGES = ("capture", "preprocess", "detect", "gesture", "filter", "render")
POINTING = ("still", "move_slow", "move_fast", "gesture_draw")  # index finger is the pointer here
# Reference categorical palette (fixed order; colour follows the entity in every chart).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
TRACKER_COLOR = dict(zip(ROBUST_TRACKERS, SERIES, strict=False))
FILTER_COLOR = dict(zip(FILTERS, SERIES, strict=False))
STAGE_COLOR = dict(zip(STAGES, SERIES, strict=False))
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


@dataclass
class Recording:
    name: str
    condition: str
    video: Path
    marker_video: Path | None
    labels: pd.DataFrame
    has_gt: bool
    fps: float

    def video_for(self, tracker: str) -> Path:
        return self.marker_video if tracker == "color" and self.marker_video else self.video


def discover(eval_dir: Path, only: list[str] | None = None) -> list[Recording]:
    recs = []
    for csv in sorted(eval_dir.glob("*.csv")):
        if only and csv.stem not in only:
            continue
        video = csv.with_suffix(".mp4")
        if not video.exists():
            continue
        marker = csv.parent / f"{csv.stem}_marker.mp4"
        lab = pd.read_csv(csv)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        recs.append(
            Recording(
                csv.stem,
                str(lab["condition"].iloc[0]),
                video,
                marker if marker.exists() else None,
                lab,
                bool(lab["gt_x"].notna().any()),
                fps,
            )
        )
    return recs


# ----------------------------------------------------------------------------- running the pipeline
_CACHE: dict = {}


def run(
    rec: Recording, tracker: str, cfg: Config, detect_every: int = 1, clahe: bool = False, filt: str = "none"
) -> pd.DataFrame:
    """Run the full pipeline over a recording; one row per frame (merged with labels)."""
    key = (rec.name, tracker, detect_every, clahe, filt)
    if key in _CACHE:
        return _CACHE[key]
    t0 = time.perf_counter()
    if tracker == "skin_bgsub":
        cfg = copy.deepcopy(cfg)
        cfg.skin.use_bgsub = True
    pipe = VisionPipeline(cfg, "skin" if tracker == "skin_bgsub" else tracker, "rules", filt, detect_every, clahe)
    src = VideoSource(str(rec.video_for(tracker)))
    w, h = src.size
    canvas, toolbar = Canvas((w, h)), Toolbar(cfg.ui, w)
    rows = []
    for fr in src:
        res = pipe.process(fr.image, fr.t)
        # "render" stage: the same work the app does per frame (stroke update + composite + toolbar)
        a = time.perf_counter()
        if res.gesture == DRAW and res.tip is not None:
            if not canvas.drawing:
                canvas.begin_stroke((0, 0, 255), 6)
            canvas.add_point(res.tip)
        else:
            canvas.end_stroke()
        out = canvas.composite(res.frame)
        toolbar.draw(out, "red", 1, False, None)
        render = (time.perf_counter() - a) * 1000
        raw = res.raw_tip or (np.nan, np.nan)
        tip = res.tip or (np.nan, np.nan)
        rows.append(
            {
                "frame": fr.index,
                "detected": res.obs.detected and res.raw_tip is not None,
                "x": raw[0],
                "y": raw[1],
                "fx": tip[0],
                "fy": tip[1],
                "gesture_raw": res.gesture_raw,
                "gesture_pred": res.gesture,
                "used_flow": res.used_flow,
                "ms_capture": fr.capture_ms,
                **{f"ms_{k}": v for k, v in res.timings.items()},
                "ms_render": render,
            }
        )
    src.close()
    pipe.close()
    df = pd.DataFrame(rows).merge(rec.labels, on="frame", how="left")
    df["t"] = df["frame"] / rec.fps
    _CACHE[key] = df
    print(
        f"  ran {rec.name:22s} {tracker:9s} every={detect_every} clahe={int(clahe)} filt={filt:7s} "
        f"det={df.detected.mean():.2f}  ({time.perf_counter() - t0:.1f}s)"
    )
    return df


def reference(rec: Recording, cfg: Config) -> pd.DataFrame:
    """Reference fingertip per frame: ground truth if present, else MediaPipe."""
    if rec.has_gt:
        return pd.DataFrame({"frame": rec.labels["frame"], "rx": rec.labels["gt_x"], "ry": rec.labels["gt_y"]})
    mp = run(rec, "mediapipe", cfg)
    return pd.DataFrame({"frame": mp["frame"], "rx": mp["x"].where(mp.detected), "ry": mp["y"].where(mp.detected)})


def ref_name(rec: Recording) -> str:
    return "ground truth" if rec.has_gt else "MediaPipe"


def errors(df: pd.DataFrame, ref: pd.DataFrame, xcol="x", ycol="y") -> pd.Series:
    m = df.merge(ref, on="frame")
    return np.hypot(m[xcol] - m["rx"], m[ycol] - m["ry"])


def filtered(df: pd.DataFrame, name: str, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Apply a temporal filter offline to a raw fingertip sequence (identical to the online stage)."""
    f = make_filter(name, cfg.filters)
    out = np.full((len(df), 2), np.nan)
    for i, (det, x, y, t) in enumerate(zip(df.detected, df.x, df.y, df.t, strict=False)):
        p = f.update((x, y) if det else None, float(t))
        if p is not None:
            out[i] = p
    return out[:, 0], out[:, 1]


def estimate_lag(sig: np.ndarray, ref: np.ndarray, max_lag: int = 12, min_lag: int = -3) -> float:
    """Lag in frames minimising mean ||sig[t] - ref[t-k]||^2 over k in [min_lag, max_lag].

    Sub-frame precision from a parabola through the cost minimum and its neighbours. A small
    negative range is searched so that filters with ~zero (or predictive, negative) lag are
    resolved instead of being clamped at 0.
    """
    ks = list(range(min_lag, max_lag + 1))
    costs = []
    for k in ks:
        if k >= 0:
            a, b = sig[k:], ref[: len(ref) - k]
        else:
            a, b = sig[: len(sig) + k], ref[-k:]
        ok = ~(np.isnan(a).any(1) | np.isnan(b).any(1))
        costs.append(np.mean(np.sum((a[ok] - b[ok]) ** 2, 1)) if ok.sum() > 10 else np.inf)
    c = np.array(costs)
    i = int(np.argmin(c))
    if 0 < i < len(ks) - 1 and np.isfinite(c[i - 1 : i + 2]).all():
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        if den > 0:
            return ks[i] + 0.5 * (c[i - 1] - c[i + 1]) / den
    return float(ks[i])


# ----------------------------------------------------------------------------- plotting helpers
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "legend.frameon": False,
        }
    )
    return plt


def _save(fig, path: Path, rect=None) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=140)
    import matplotlib.pyplot as plt

    plt.close(fig)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)

    def fmt(v) -> str:
        if isinstance(v, (float, np.floating)) and not np.isnan(v):
            return floatfmt.format(v)
        return "-" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- experiments
def exp_performance(rec: Recording, cfg: Config, out: Path) -> pd.DataFrame:
    rows = []
    for tr in TRACKERS:
        df = run(rec, tr, cfg, filt="oneeuro")
        d = {s: df[f"ms_{s}"].iloc[5:].mean() for s in STAGES}  # skip warm-up frames
        total = sum(d.values())
        rows.append(
            {
                "tracker": tr,
                **{f"{s}_ms": v for s, v in d.items()},
                "total_ms": total,
                "fps_end_to_end": 1000 / total,
                "fps_vision_only": 1000 / (total - d["capture"] - d["render"]),
            }
        )
    res = pd.DataFrame(rows)
    res.to_csv(out / "perf.csv", index=False)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    left = np.zeros(len(res))
    for s in STAGES:
        v = res[f"{s}_ms"].to_numpy()
        ax.barh(res.tracker, v, left=left, color=STAGE_COLOR[s], label=s, height=0.55, edgecolor=SURFACE, linewidth=2)
        left += v
    for i, (tot, fps) in enumerate(zip(res.total_ms, res.fps_end_to_end, strict=False)):
        ax.text(tot + 0.5, i, f"{tot:.1f} ms  ({fps:.0f} FPS)", va="center", color=INK2, fontsize=8)
    ax.set_xlabel("mean latency per frame (ms)")
    ax.set_xlim(0, left.max() * 1.35)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
    ax.set_title(f"Per-stage latency ({rec.name})", pad=26)
    _save(fig, out / "perf_latency.png")
    return res


def exp_jitter_lag(rec: Recording, cfg: Config, out: Path, max_valid_err: float = 25.0) -> pd.DataFrame:
    """Jitter (still segment) and lag (moving segments) of each filter on each tracker's raw output.

    Trackers that do not see the hand (<50 % detection while still) are skipped; trackers whose
    pointing error vs ground truth exceeds ``max_valid_err`` are flagged ``valid=False`` because
    their raw signal is not tracking the fingertip, so filter statistics on it are meaningless.
    """
    rows = []
    ref = reference(rec, cfg)
    m_ref = rec.labels[["frame"]].merge(ref, on="frame")
    for tr in TRACKERS:
        df = run(rec, tr, cfg)
        if df.loc[df.segment == "still", "detected"].mean() < 0.5:
            continue  # tracker cannot see the hand in this video; skip
        pt = df[df.segment.isin(POINTING) & df.detected]
        med = errors(pt, ref).median() if rec.has_gt else np.nan
        valid = not (rec.has_gt and med > max_valid_err)
        still = ((df.segment == "still") & (df.t - df.t[df.segment == "still"].min() > 0.5)).to_numpy()
        move = df.segment.isin(["move_slow", "move_fast"]).to_numpy()
        raw = df[["x", "y"]].to_numpy()
        gt = m_ref[["rx", "ry"]].to_numpy()
        for fn in FILTERS:
            fx, fy = filtered(df, fn, cfg)
            p = np.stack([fx, fy], 1)
            ps = p[still]
            ps = ps[~np.isnan(ps).any(1)]
            jitter = float(np.sqrt(np.mean(np.sum((ps - ps.mean(0)) ** 2, 1)))) if len(ps) > 5 else np.nan
            lag_f = estimate_lag(p[move], raw[move])
            err_move = np.hypot(*(p[move] - gt[move]).T)
            rows.append(
                {
                    "tracker": tr,
                    "filter": fn,
                    "jitter_px": jitter,
                    "lag_frames": lag_f,
                    "lag_ms": lag_f * 1000 / rec.fps,
                    "move_err_mean_px": np.nanmean(err_move),
                    "valid": valid,
                    "reference": ref_name(rec),
                }
            )
    if rec.has_gt:
        lab = rec.labels
        t_still = lab.t[lab.segment == "still"].min()
        g = lab.loc[(lab.segment == "still") & (lab.t - t_still > 0.5), ["gt_x", "gt_y"]].to_numpy()
        rows.append(
            {
                "tracker": "(true motion)",
                "filter": "-",
                "jitter_px": float(np.sqrt(np.mean(np.sum((g - g.mean(0)) ** 2, 1)))),
                "lag_frames": 0.0,
                "lag_ms": 0.0,
                "move_err_mean_px": 0.0,
                "valid": True,
                "reference": "ground truth",
            }
        )
    res = pd.DataFrame(rows)
    res.to_csv(out / "jitter_lag.csv", index=False)

    plt = _plt()
    r = res[(res["filter"] != "-") & res["valid"]]
    trs = list(dict.fromkeys(r.tracker))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    width = 0.8 / len(FILTERS)
    for j, fn in enumerate(FILTERS):
        sub = r[r["filter"] == fn].set_index("tracker").reindex(trs)
        xs = np.arange(len(trs)) + (j - 1.5) * width
        axes[0].bar(xs, sub.jitter_px, width * 0.9, color=FILTER_COLOR[fn], label=fn)
        axes[1].bar(xs, sub.lag_ms, width * 0.9, color=FILTER_COLOR[fn], label=fn)
        for x, v1, v2 in zip(xs, sub.jitter_px, sub.lag_ms, strict=False):
            axes[0].text(x, v1, f"{v1:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
            axes[1].text(x, max(v2, 0), f"{v2:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    for ax, t, yl in (
        (axes[0], "Jitter while held still (lower = steadier)", "RMS deviation (px)"),
        (axes[1], "Lag on a moving fingertip (lower = more responsive)", "lag vs unfiltered (ms)"),
    ):
        ax.set_xticks(range(len(trs)), trs)
        ax.set_title(t)
        ax.set_ylabel(yl)
    axes[1].axhline(0, color=INK2, lw=0.8)
    axes[0].legend(title="filter", fontsize=8)
    _save(fig, out / "jitter_lag.png")
    return res


def exp_accuracy(rec: Recording, cfg: Config, out: Path) -> tuple[pd.DataFrame, dict]:
    rows, errs = [], {}
    ref = reference(rec, cfg)
    for tr in TRACKERS:
        if tr == "mediapipe" and not rec.has_gt:
            continue  # MediaPipe *is* the reference for real videos
        df = run(rec, tr, cfg)
        pt = df[df.segment.isin(POINTING)]
        e = errors(pt[pt.detected], ref).dropna()
        errs[tr] = e.to_numpy()
        rows.append(
            {
                "tracker": tr,
                "detected_pct": 100 * pt.detected.mean(),
                "mean_err_px": e.mean(),
                "median_err_px": e.median(),
                "p90_err_px": e.quantile(0.9),
                "pct_within_10px": 100 * (e < 10).mean(),
                "reference": ref_name(rec),
                "video": rec.name,
            }
        )
    res = pd.DataFrame(rows)
    res.to_csv(out / "accuracy.csv", index=False)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for tr, e in errs.items():
        if len(e):
            s = np.sort(e)
            ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=TRACKER_COLOR[tr], lw=2, label=tr)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel(f"fingertip error vs {ref_name(rec)} (px, log above 10)")
    ax.set_ylabel("fraction of detected frames")
    ax.set_title(f"Fingertip error CDF ({rec.name})")
    ax.legend()
    _save(fig, out / "error_cdf.png")
    return res, errs


def exp_flow(rec: Recording, cfg: Config, out: Path, steps=(1, 2, 3, 5)) -> pd.DataFrame:
    rows = []
    ref = reference(rec, cfg)
    for tr in TRACKERS:
        for n in steps:
            df = run(rec, tr, cfg, detect_every=n)
            vis = df[["ms_preprocess", "ms_detect", "ms_gesture", "ms_filter"]].iloc[5:].sum(axis=1).mean()
            pt = df[df.segment.isin(POINTING)]
            e = errors(pt[pt.detected], ref).dropna()
            rows.append(
                {
                    "tracker": tr,
                    "detect_every": n,
                    "vision_ms": vis,
                    "fps_vision": 1000 / vis,
                    "detect_ms_on_detector_frames": df.loc[~df.used_flow, "ms_detect"].iloc[5:].mean(),
                    "detect_ms_on_flow_frames": df.loc[df.used_flow, "ms_detect"].mean()
                    if df.used_flow.any()
                    else np.nan,
                    "flow_frames_pct": 100 * df.used_flow.mean(),
                    "detected_pct": 100 * pt.detected.mean(),
                    "mean_err_px": e.mean(),
                    "median_err_px": e.median(),
                    "reference": ref_name(rec),
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(out / "flow_tradeoff.csv", index=False)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for tr in TRACKERS:
        s = res[res.tracker == tr]
        if s.mean_err_px.notna().any():
            ax.plot(s.fps_vision, s.mean_err_px, "-o", color=TRACKER_COLOR[tr], lw=2, ms=7, label=tr)
            for j, (_, r) in enumerate(s.iterrows()):
                ax.annotate(
                    f"N={r.detect_every}",
                    (r.fps_vision, r.mean_err_px),
                    textcoords="offset points",
                    xytext=(3, 6 if j % 2 == 0 else -11),
                    fontsize=7,
                    color=INK2,
                )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("vision-pipeline FPS (log)")
    ax.set_ylabel(f"mean fingertip error vs {ref_name(rec)} (px, log)")
    ax.set_title("Optical flow between detections: speed vs accuracy")
    ax.legend()
    _save(fig, out / "flow_tradeoff.png")
    return res


def gesture_video_acc(df: pd.DataFrame, settle: int = 6) -> float:
    """Per-frame debounced gesture accuracy on gesture_* segments (first frames of each segment skipped)."""
    g = df[df.segment.astype(str).str.startswith("gesture_")].copy()
    if g.empty:
        return np.nan
    g["seg_id"] = (g.segment != g.segment.shift()).cumsum()
    g["k"] = g.groupby("seg_id").cumcount()
    g = g[g.k >= settle]
    return float((g.gesture_pred == g.gesture).mean())


def exp_robustness(recs: list[Recording], cfg: Config, out: Path) -> pd.DataFrame:
    rows = []
    for rec in recs:
        ref = reference(rec, cfg)
        for tr in ROBUST_TRACKERS:
            for clahe in (False, True):
                df = run(rec, tr, cfg, clahe=clahe)
                pt = df[df.segment.isin(POINTING)]
                e = errors(pt[pt.detected], ref).dropna()
                rows.append(
                    {
                        "video": rec.name,
                        "condition": rec.condition,
                        "tracker": tr,
                        "clahe": clahe,
                        "detected_pct": 100 * pt.detected.mean(),
                        "median_err_px": e.median() if len(e) else np.nan,
                        "gesture_acc_pct": np.nan
                        if tr == "color"
                        else 100 * gesture_video_acc(df),  # pen has no gestures
                        "reference": ref_name(rec),
                    }
                )
    res = pd.DataFrame(rows)
    res.to_csv(out / "robustness.csv", index=False)
    plt = _plt()
    conds = list(dict.fromkeys(res.condition))
    fig, axes = plt.subplots(1, len(ROBUST_TRACKERS), figsize=(12, 3.0), sharey=True)
    for ax, tr in zip(axes, ROBUST_TRACKERS, strict=False):
        s = res[res.tracker == tr]
        for j, clahe in enumerate((False, True)):
            v = s[s.clahe == clahe].groupby("condition").detected_pct.mean().reindex(conds)
            ax.bar(
                np.arange(len(conds)) + (j - 0.5) * 0.38,
                v,
                0.36,
                color=SERIES[j],
                label="CLAHE on" if clahe else "CLAHE off",
            )
            for x, val in zip(np.arange(len(conds)) + (j - 0.5) * 0.38, v, strict=False):
                ax.text(x, (val if np.isfinite(val) else 0) + 2, f"{val:.0f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(range(len(conds)), conds)
        ax.set_title(tr)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("detection rate on pointing frames (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", fontsize=8)
    _save(fig, out / "robustness.png", rect=(0, 0, 1, 0.9))
    return res


def exp_gestures(out: Path) -> pd.DataFrame:
    from air_canvas.gestures import train

    real = DATA_DIR / "gestures.csv"
    # --save none: evaluating must not overwrite the deployed models/gesture_clf.joblib.
    args = ["--shift-test", "--save", "none", "--out", str(out)] + (["--data", str(real)] if real.exists() else [])
    return pd.DataFrame(train.main(args))


# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default=str(EVAL_DIR))
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--only", nargs="*", default=None, help="recording stems to use")
    ap.add_argument("--primary", default=None, help="recording for experiments 1-5 (default: *normal*)")
    ap.add_argument("--skip-gestures", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    recs = discover(Path(args.eval_dir), args.only)
    if not recs:
        raise SystemExit(f"No recordings in {args.eval_dir}. Run `python record.py --synthetic` or record real videos.")
    primary = next((r for r in recs if r.name == args.primary), None) or next(
        (r for r in recs if r.condition == "normal"), recs[0]
    )
    print(f"[eval] recordings: {[r.name for r in recs]}; primary = {primary.name} (reference: {ref_name(primary)})")

    perf = exp_performance(primary, cfg, out)
    jl = exp_jitter_lag(primary, cfg, out)
    acc, _ = exp_accuracy(primary, cfg, out)
    flow = exp_flow(primary, cfg, out)
    rob = exp_robustness(recs, cfg, out)
    gest = None if args.skip_gestures else exp_gestures(out)

    cpu = platform.processor() or platform.machine()
    hw = (
        f"{platform.system()} {platform.release()}, {cpu}, Python {platform.python_version()}, OpenCV {cv2.__version__}"
    )
    parts = [
        f"# Evaluation summary\n\nGenerated {time.strftime('%Y-%m-%d %H:%M')} on {hw}.\n",
        f"Primary recording: `{primary.name}` (reference = {ref_name(primary)}). Recordings: "
        + ", ".join(f"`{r.name}`" for r in recs)
        + "\n",
        "## 1. Performance\n",
        md_table(perf[["tracker", *[f"{s}_ms" for s in STAGES], "total_ms", "fps_end_to_end", "fps_vision_only"]]),
        "\n![latency](perf_latency.png)\n",
        "## 2-3. Jitter and lag per filter\n",
        md_table(jl[["tracker", "filter", "jitter_px", "lag_ms", "move_err_mean_px", "valid"]]),
        "\n![jitter and lag](jitter_lag.png)\n",
        "## 4. Tracking accuracy\n",
        md_table(acc.drop(columns=["video"])),
        "\n![error cdf](error_cdf.png)\n",
        "## 5. Optical-flow trade-off\n",
        md_table(
            flow[
                [
                    "tracker",
                    "detect_every",
                    "fps_vision",
                    "flow_frames_pct",
                    "detected_pct",
                    "mean_err_px",
                    "median_err_px",
                ]
            ]
        ),
        "\n![flow](flow_tradeoff.png)\n",
        "## 7. Robustness\n",
        md_table(rob.drop(columns=["reference"])),
        "\n![robustness](robustness.png)\n",
    ]
    if gest is not None:
        parts += [
            "## 6. Gesture recognition (landmark dataset)\n",
            md_table(gest, "{:.3f}"),
            "\nConfusion matrices: " + ", ".join(f"![{m}](confusion_{m}.png)" for m in gest.method) + "\n",
        ]
    (out / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"[eval] wrote results to {out} (see summary.md)")


if __name__ == "__main__":
    main()
