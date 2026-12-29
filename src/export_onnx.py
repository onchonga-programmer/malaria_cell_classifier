"""Export MobileNetV2 to ONNX and check it reproduces the Kaggle validation predictions.

    uv run --group train python -m src.export_onnx
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from torch import nn

from src.evaluate import metrics_at
from src.preprocess import preprocess
from src.train_transfer import SIZE, Classifier

WEIGHTS = Path("models/mobilenet_v2.pt")
ONNX = Path("models/malaria.onnx")
REPORT = Path("reports/mobilenet_v2")


class WithSigmoid(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x))


def key(path: str) -> tuple:
    """Identify an image by class folder and filename, on any machine."""
    return Path(path).parent.name, Path(path).name


def main():
    model = Classifier("mobilenet_v2")  # downloads ImageNet weights once, then overwritten
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    torch.onnx.export(
        WithSigmoid(model).eval(),
        (torch.zeros(2, 3, SIZE, SIZE),),
        ONNX,
        input_names=["image"],
        output_names=["probability"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        dynamo=True,
        external_data=False,  # keep everything in one file
    )

    threshold = json.loads((REPORT / "val_metrics.json").read_text())["threshold"]
    kaggle = pd.read_csv(REPORT / "val_predictions.csv")
    local = {key(p): p for p in pd.read_csv("data/splits.csv").path}

    session = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    probs = []
    for start in range(0, len(kaggle), 64):
        batch = []
        for path in kaggle.path[start : start + 64]:
            with Image.open(local[key(path)]) as img:
                batch.append(preprocess(img, SIZE))
        probs.append(session.run(None, {"image": np.stack(batch)})[0])
    p = np.concatenate(probs)

    diff = np.abs(p - kaggle.prob.to_numpy())
    flipped = int(((p >= threshold) != (kaggle.prob.to_numpy() >= threshold)).sum())
    m = metrics_at(kaggle.label.to_numpy(), p, threshold)
    print(f"size {ONNX.stat().st_size / 1e6:.1f} MB")
    print(f"max difference {diff.max():.5f}, decisions changed {flipped} of {len(p)}")
    print(f"recall {m['recall']:.4f} precision {m['precision']:.4f} fn {m['fn']} fp {m['fp']}")

    meta = {"model": "mobilenet_v2", "input_size": SIZE, "threshold": threshold}
    Path("models/metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
