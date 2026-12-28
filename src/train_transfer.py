"""Fine-tune MobileNetV2 and EfficientNet-B0 at 224px on Kaggle. Never reads the test split.

From the repo root in a Kaggle notebook (GPU and Internet on):
    !python -m src.train_transfer
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from src.data import CellDataset
from src.evaluate import metrics_at, threshold_for_recall

SIZE = 224


class Classifier(nn.Module):
    """Takes images in [0, 1] and normalizes inside, so the ONNX export includes it."""

    def __init__(self, name: str):
        super().__init__()
        self.net = getattr(models, name)(weights="DEFAULT")
        self.net.classifier[1] = nn.Linear(self.net.classifier[1].in_features, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std).squeeze(1)


def local_splits(splits: Path, root: Path) -> Path:
    """Point each row of your splits.csv at the same image in Kaggle's copy."""
    files = {}
    for p in root.rglob("*.png"):
        files.setdefault((p.parent.name, p.name), str(p))
    df = pd.read_csv(splits)
    df["path"] = [files.get((Path(p).parent.name, Path(p).name)) for p in df.path]
    missing = int(df.path.isna().sum())
    assert missing == 0, f"{missing} images in splits.csv not found under {root}"
    out = Path("splits_kaggle.csv")
    df.to_csv(out, index=False)
    return out


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return np.concatenate([torch.sigmoid(model(x.to(device))).cpu().numpy() for x, _ in loader])


def train_one(name, train_dl, val_dl, args, device):
    torch.manual_seed(42)
    model = Classifier(name).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    val_df = val_dl.dataset.df
    y = val_df.label.to_numpy()
    out = Path("reports") / name
    out.mkdir(parents=True, exist_ok=True)
    weights, best = Path("models") / f"{name}.pt", 0.0

    for epoch in range(1, args.head_epochs + args.epochs + 1):
        head_only = epoch <= args.head_epochs
        if epoch in (1, args.head_epochs + 1):  # new phase, new optimizer
            for p in model.net.features.parameters():
                p.requires_grad = not head_only
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-3 if head_only else 1e-4, weight_decay=1e-4)
        model.train()
        if head_only:
            model.net.features.eval()  # keep ImageNet BatchNorm statistics
        total = 0.0
        for x, target in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), target.to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(target)
        score = average_precision_score(y, predict(model, val_dl, device))
        print(f"{name} epoch {epoch:02d} train_loss {total / len(train_dl.dataset):.4f} val PR-AUC {score:.4f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), weights)

    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    p = predict(model, val_dl, device)
    t = threshold_for_recall(y, p, 0.97)
    preds = val_df.assign(prob=p)
    preds.to_csv(out / "val_predictions.csv", index=False)
    wrong = preds[(preds.prob >= t) != (preds.label == 1)].patient.value_counts()

    model.cpu().eval()
    one = torch.zeros(1, 3, SIZE, SIZE)
    with torch.no_grad():
        model(one)  # warm-up
        start = time.perf_counter()
        for _ in range(20):
            model(one)
    result = {
        "model": name, "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)), **metrics_at(y, p, t),
        "errors": {k: int(wrong.get(k, 0)) for k in ("P29", "P141", "P145")},
        "size_mb": round(weights.stat().st_size / 1e6, 1),
        "cpu_ms": round((time.perf_counter() - start) / 20 * 1000, 1),
    }
    (out / "val_metrics.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/kaggle/input", type=Path)
    ap.add_argument("--splits", type=Path, help="default: the splits.csv found under --data-root")
    ap.add_argument("--head-epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=8, help="fine-tuning epochs")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    splits = args.splits or next(args.data_root.rglob("splits.csv"), None)
    assert splits, "upload data/splits.csv as a Kaggle dataset and add it to the notebook"
    csv = str(local_splits(splits, args.data_root))
    loader = {"batch_size": args.batch_size, "num_workers": 4, "pin_memory": True}
    train_dl = DataLoader(CellDataset("train", SIZE, csv), shuffle=True, **loader)
    val_dl = DataLoader(CellDataset("val", SIZE, csv), shuffle=False, **loader)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    Path("models").mkdir(exist_ok=True)

    for name in ("mobilenet_v2", "efficientnet_b0"):
        print(json.dumps(train_one(name, train_dl, val_dl, args, device), indent=2))


if __name__ == "__main__":
    main()
