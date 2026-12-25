"""Evaluate a saved model: confusion matrices, threshold trade-off, chosen threshold.

Pick the threshold on validation:
    uv run --group train python -m src.evaluate --target-recall 0.97
Final, one-off test run with the threshold already chosen:
    uv run --group train python -m src.evaluate --split test --threshold <value>
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from src.data import CellDataset
from src.train import BaselineCNN


@torch.no_grad()
def predict(weights: str, split: str, batch_size: int) -> pd.DataFrame:
    """Return the split's rows with a `prob` column (probability of Parasitized)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BaselineCNN().to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()

    ds = CellDataset(split, size=128)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    probs = [torch.sigmoid(model(x.to(device))).cpu().numpy() for x, _ in loader]
    return ds.df.assign(prob=np.concatenate(probs))


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold whose recall (using p >= threshold) is at least `target`."""
    positives = np.sort(p[y == 1])[::-1]
    needed = math.ceil(target * len(positives) - 1e-9)
    return float(positives[needed - 1])


def metrics_at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": recall, "precision": precision, "specificity": specificity,
    }


def patient_bootstrap(df: pd.DataFrame, t: float, n: int = 1000, seed: int = 42) -> dict:
    """95% intervals for recall and precision, resampling whole patients.

    The threshold is held fixed, so this does not include the uncertainty of choosing it.
    """
    rng = np.random.default_rng(seed)
    groups = [(g.label.to_numpy(), g.prob.to_numpy()) for _, g in df.groupby("patient")]
    results = []
    for _ in range(n):
        picks = rng.integers(len(groups), size=len(groups))
        y = np.concatenate([groups[i][0] for i in picks])
        p = np.concatenate([groups[i][1] for i in picks])
        results.append(metrics_at(y, p, t))
    return {
        k: np.nanpercentile([r[k] for r in results], [2.5, 97.5]).round(4).tolist()
        for k in ("recall", "precision")
    }


def show(title: str, m: dict) -> None:
    print(f"\n{title} (threshold {m['threshold']:.4f})")
    print("                    pred Uninfected  pred Parasitized")
    print(f"  true Uninfected   {m['tn']:>15}  {m['fp']:>16}")
    print(f"  true Parasitized  {m['fn']:>15}  {m['tp']:>16}")
    print(
        f"  recall {m['recall']:.4f}  precision {m['precision']:.4f}  "
        f"specificity {m['specificity']:.4f}"
    )


def plot(y: np.ndarray, p: np.ndarray, t: float, path: Path) -> None:
    ts = np.unique(np.quantile(p, np.linspace(0, 1, 500)))
    rows = [metrics_at(y, p, x) for x in ts]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key in ("recall", "precision", "specificity"):
        ax.plot(ts, [r[key] for r in rows], label=key)
    ax.axvline(t, color="grey", linestyle="--", label=f"chosen {t:.3f}")
    ax.set(xlabel="threshold", ylabel="score", ylim=(0.8, 1.005))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/baseline.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--target-recall", type=float, default=0.97)
    ap.add_argument("--threshold", type=float, help="use this threshold (required for test)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="reports/baseline")
    args = ap.parse_args()
    if args.split == "test" and args.threshold is None:
        ap.error("--split test needs --threshold, chosen beforehand on validation")
    if not 0 < args.target_recall <= 1:
        ap.error("--target-recall must be in (0, 1]")

    df = predict(args.weights, args.split, args.batch_size)
    y, p = df.label.to_numpy(), df.prob.to_numpy()
    t = args.threshold
    if t is None:
        t = threshold_for_recall(y, p, args.target_recall)

    auc, ap_score = roc_auc_score(y, p), average_precision_score(y, p)
    print(f"{args.split}: {len(df)} images, {df.patient.nunique()} patients")
    print(f"ROC-AUC {auc:.4f}  PR-AUC {ap_score:.4f}")

    default, chosen = metrics_at(y, p, 0.5), metrics_at(y, p, t)
    show("Default", default)
    show("Chosen", chosen)

    if args.split == "val":
        print("\ntarget recall  threshold  recall  precision  missed  false alarms")
        for target in (0.95, 0.96, 0.97, 0.98, 0.99):
            m = metrics_at(y, p, threshold_for_recall(y, p, target))
            print(
                f"{target:>13.2f}  {m['threshold']:>9.4f}  {m['recall']:.4f}  "
                f"{m['precision']:>9.4f}  {m['fn']:>6}  {m['fp']:>12}"
            )

    ci = patient_bootstrap(df, t)
    print(f"\n95% interval over patients: recall {ci['recall']}, precision {ci['precision']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.split}_predictions.csv", index=False)
    summary = {
        "split": args.split, "roc_auc": float(auc), "pr_auc": float(ap_score),
        "default": default, "chosen": chosen, "ci95": ci,
    }
    (out / f"{args.split}_metrics.json").write_text(json.dumps(summary, indent=2))
    plot(y, p, t, out / f"{args.split}_thresholds.png")
    print(f"\nSaved predictions, metrics and plot to {out}/")


if __name__ == "__main__":
    main()
