"""One-off evaluation of models/malaria.onnx on the test split.

    uv run --group train python -m src.test_onnx
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluate import metrics_at, patient_bootstrap
from src.preprocess import preprocess

OUT = Path("reports/final")


def main():
    result_file = OUT / "test_metrics.json"
    if result_file.exists():
        raise SystemExit(f"Test already run. See {result_file}")

    meta = json.loads(Path("models/metadata.json").read_text())
    size, threshold = meta["input_size"], meta["threshold"]
    df = pd.read_csv("data/splits.csv").query("split == 'test'").reset_index(drop=True)
    session = ort.InferenceSession("models/malaria.onnx", providers=["CPUExecutionProvider"])

    probs = []
    for start in range(0, len(df), 64):
        batch = []
        for path in df.path[start : start + 64]:
            with Image.open(path) as img:
                batch.append(preprocess(img, size))
        probs.append(session.run(None, {"image": np.stack(batch)})[0])
    df["prob"] = np.concatenate(probs)

    y, p = df.label.to_numpy(), df.prob.to_numpy()
    result = {
        "images": len(df), "patients": int(df.patient.nunique()),
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        **metrics_at(y, p, threshold), "ci95": patient_bootstrap(df, threshold),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "test_predictions.csv", index=False)
    result_file.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
