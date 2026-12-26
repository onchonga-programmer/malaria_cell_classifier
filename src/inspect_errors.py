"""Show the most confident validation mistakes and which patients they come from.

    uv run --group train python -m src.inspect_errors
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

OUT = Path("reports/baseline")

df = pd.read_csv(OUT / "val_predictions.csv")
t = json.loads((OUT / "val_metrics.json").read_text())["chosen"]["threshold"]
pred = df.prob >= t
df["fn"] = (df.label == 1) & ~pred
df["fp"] = (df.label == 0) & pred

# Errors per patient, worst first
per_patient = df.groupby("patient").agg(images=("label", "size"), fn=("fn", "sum"), fp=("fp", "sum"))
per_patient["error_rate"] = (per_patient.fn + per_patient.fp) / per_patient.images
print(per_patient.sort_values(["error_rate"], ascending=False).head(10).round(3).to_string())

for kind, ascending in (("fn", True), ("fp", False)):  # most confident mistakes first
    rows = df[df[kind]].sort_values("prob", ascending=ascending).head(20)
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows.itertuples()):
        with Image.open(row.path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"p={row.prob:.3f}  {row.patient}", fontsize=9)
    fig.suptitle("False negatives (missed)" if kind == "fn" else "False positives (false alarms)")
    fig.tight_layout()
    fig.savefig(OUT / f"{kind}_examples.png", dpi=150)
    plt.close(fig)
    print(f"saved {OUT}/{kind}_examples.png")
