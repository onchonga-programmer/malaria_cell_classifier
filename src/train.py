"""Baseline CNN. Trains on the train split, selects the best epoch on validation.

Usage: uv run --group train python -m src.train --epochs 15
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from torch import nn

from src.data import make_loaders


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)  # one logit per image


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    losses, probs, labels = [], [], []
    for x, y in loader:
        logits = model(x.to(device))
        losses.append(loss_fn(logits, y.to(device)).item() * len(y))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    p, y = np.concatenate(probs), np.concatenate(labels)
    pred = p >= 0.5
    return {
        "loss": sum(losses) / len(y),
        "acc": (pred == y).mean(),
        "auc": roc_auc_score(y, p),
        "recall": recall_score(y, pred),
        "precision": precision_score(y, pred),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders = make_loaders(size=128, batch_size=args.batch_size)
    model = BaselineCNN().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    Path("models").mkdir(exist_ok=True)
    best_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
        m = evaluate(model, loaders["val"], loss_fn, device)
        print(
            f"epoch {epoch:02d} train_loss {running / len(loaders['train'].dataset):.4f} "
            f"val_loss {m['loss']:.4f} acc {m['acc']:.4f} auc {m['auc']:.4f} "
            f"recall {m['recall']:.4f} precision {m['precision']:.4f}"
        )
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            torch.save(model.state_dict(), "models/baseline.pt")
    print(f"best val AUC {best_auc:.4f} (saved models/baseline.pt)")


if __name__ == "__main__":
    main()
