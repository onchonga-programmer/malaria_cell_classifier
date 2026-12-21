"""Patient-grouped, label-stratified train/val/test split (about 70/15/15)."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_DIR = Path("data/cell_images")
OUT = Path("data/splits.csv")
CLASSES = {"Parasitized": 1, "Uninfected": 0}
SEED = 42

# Sorted so the split is the same on every machine
df = pd.DataFrame(
    [
        {"path": str(p), "label": label}
        for c, label in CLASSES.items()
        for p in sorted((DATA_DIR / c).glob("*.png"))
    ]
)

# Patient ID is P<number> when present, otherwise the leading C<number>
name = df.path.map(lambda p: Path(p).name)
case = name.str.extract(r"^(C\d+)", expand=False)
patient = name.str.extract(r"^C\d+(P\d+)", expand=False)
df["patient"] = patient.fillna(case)
assert df.patient.notna().all(), name[df.patient.isna()].head().tolist()

# Sanity check: a case number seen both with and without a P number
mixed = set(case[patient.notna()]) & set(case[patient.isna()])
print("case IDs both with and without P:", sorted(mixed))

# 20 folds of about 5% each: 3 for test, 3 for val, 14 for train
folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
df["split"] = "train"
for i, (_, idx) in enumerate(folds.split(df, df.label, groups=df.patient)):
    if i < 3:
        df.loc[idx, "split"] = "test"
    elif i < 6:
        df.loc[idx, "split"] = "val"

assert (df.groupby("patient").split.nunique() == 1).all(), "patient leakage"

df.to_csv(OUT, index=False)
print(df.groupby(["split", "label"]).size().unstack())
print(df.groupby("split").patient.nunique())