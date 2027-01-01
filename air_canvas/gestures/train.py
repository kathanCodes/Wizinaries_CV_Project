"""Train and compare gesture classifiers: MLP vs SVM vs kNN (+ the rule-based baseline).

python -m air_canvas.gestures.train                          # uses data/gestures.csv, else synthetic
python -m air_canvas.gestures.train --data data/a.csv data/b.csv --save mlp

Outputs (results/): gesture_metrics.csv, gesture_report_<method>.txt, confusion_<method>.png
Model: models/gesture_clf.joblib  ({"model": sklearn Pipeline, "classes", "rotate"})
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..config import DATA_DIR, GESTURE_CLASSES, MODELS_DIR, RESULTS_DIR, GestureConfig
from . import rules
from .collect_data import load_dataset, synthesize
from .features import landmark_features


def build_models(seed: int = 42) -> dict:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return {
        "mlp": make_pipeline(
            StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, max_iter=1500, early_stopping=True, random_state=seed)
        ),
        "svm": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", random_state=seed)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def save_confusion(cm: np.ndarray, labels, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if norm[i, j] > 0.5 else "black",
            )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_method(name, y_true, y_pred, labels, out_dir: Path, extra: dict) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    (out_dir / f"gesture_report_{name}.txt").write_text(
        classification_report(y_true, y_pred, labels=labels, zero_division=0, digits=3)
    )
    save_confusion(
        confusion_matrix(y_true, y_pred, labels=labels),
        labels,
        f"{name} (acc {accuracy_score(y_true, y_pred):.3f})",
        out_dir / f"confusion_{name}.png",
    )
    return {
        "method": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        **extra,
    }


def main(argv=None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", default=None, help="CSV file(s) from collect_data.py")
    ap.add_argument(
        "--save",
        choices=["mlp", "svm", "knn", "best", "none"],
        default="mlp",
        help="classifier to refit on all data and save to models/gesture_clf.joblib ('none' = evaluate only)",
    )
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--no-rotate", action="store_true", help="disable rotation normalisation")
    ap.add_argument(
        "--shift-test",
        action="store_true",
        help="also test on a harder synthetic set (more noise / pose variation) to probe robustness",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(RESULTS_DIR))
    args = ap.parse_args(argv)

    import joblib
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in args.data] if args.data else [DATA_DIR / "gestures.csv"]
    if not all(p.exists() for p in paths):
        syn = DATA_DIR / "gestures_synthetic.csv"
        print(f"[train] {paths} not found -> using synthetic dataset {syn}")
        if not syn.exists():
            synthesize(3000, syn)
        paths = [syn]
    lm, y, hand = load_dataset(paths)
    rotate = not args.no_rotate
    X = np.stack([landmark_features(l, rotate, h) for l, h in zip(lm, hand, strict=False)])
    labels = [c for c in GESTURE_CLASSES if c in set(y)]
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=args.test_size, stratify=y, random_state=args.seed)
    names = [p.name for p in paths]
    print(f"[train] {len(y)} samples, {len(labels)} classes, train {len(tr)} / test {len(te)}, data={names}")

    gcfg = GestureConfig()
    rows = []
    a = time.perf_counter()
    y_rules = np.array([rules.classify(lm[i], gcfg, hand[i]) for i in te])
    rule_ms = (time.perf_counter() - a) * 1000 / len(te)
    rows.append(
        evaluate_method(
            "rules",
            y[te],
            y_rules,
            labels,
            out_dir,
            {"cv_acc_mean": np.nan, "cv_acc_std": np.nan, "train_s": 0.0, "infer_ms": rule_ms},
        )
    )
    fitted = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    for name, model in build_models(args.seed).items():
        cv_scores = cross_val_score(model, X[tr], y[tr], cv=cv)
        a = time.perf_counter()
        model.fit(X[tr], y[tr])
        train_s = time.perf_counter() - a
        a = time.perf_counter()
        pred = model.predict(X[te])
        infer_ms = (time.perf_counter() - a) * 1000 / len(te)
        fitted[name] = model
        rows.append(
            evaluate_method(
                name,
                y[te],
                pred,
                labels,
                out_dir,
                {
                    "cv_acc_mean": cv_scores.mean(),
                    "cv_acc_std": cv_scores.std(),
                    "train_s": train_s,
                    "infer_ms": infer_ms,
                },
            )
        )

    if args.shift_test:
        # Distribution shift: noisier landmarks and stronger pose variation than training.
        tmp = out_dir / "_shift.csv"
        synthesize(1200, tmp, variation=1.3, noise=0.07, seed=7)
        lm2, y2, h2 = load_dataset([tmp])
        tmp.unlink()
        X2 = np.stack([landmark_features(l, rotate, h) for l, h in zip(lm2, h2, strict=False)])
        from sklearn.metrics import accuracy_score, f1_score

        for r in rows:
            pred = (
                np.array([rules.classify(l, gcfg, h) for l, h in zip(lm2, h2, strict=False)])
                if r["method"] == "rules"
                else fitted[r["method"]].predict(X2)
            )
            r["shift_accuracy"] = accuracy_score(y2, pred)
            r["shift_macro_f1"] = f1_score(y2, pred, labels=labels, average="macro", zero_division=0)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "gesture_metrics.csv", index=False)
    print(df.round(4).to_string(index=False))

    choice = args.save
    if choice == "none":
        return rows
    if choice == "best":
        choice = max((r for r in rows if r["method"] != "rules"), key=lambda r: r["macro_f1"])["method"]
    MODELS_DIR.mkdir(exist_ok=True)
    final = build_models(args.seed)[choice].fit(X, y)  # refit on all data for deployment
    joblib.dump({"model": final, "classes": labels, "rotate": rotate, "method": choice}, gcfg.model_path)
    print(f"[train] saved {choice} model to {gcfg.model_path}")
    return rows


if __name__ == "__main__":
    main()
