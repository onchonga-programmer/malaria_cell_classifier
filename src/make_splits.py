from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path("data/cell_images")
CLASSES = {"Uninfected": 0, "Parasitized": 1}
SEED = 42

rows = [
    {"path": str(p), "label": label}
    for c, label in CLASSES.items()
    for p in sorted((DATA / c).glob("*.png"))
]
df = pd.DataFrame(rows)

train, temp = train_test_split(
    df, test_size=0.30, stratify=df["label"], random_state=SEED
)
val, test = train_test_split(
    temp, test_size=0.50, stratify=temp["label"], random_state=SEED
)

train = train.assign(split="train")
val = val.assign(split="val")
test = test.assign(split="test")

out = pd.concat([train, val, test]).reset_index(drop=True)
Path("data").mkdir(exist_ok=True)
out.to_csv("data/splits.csv", index=False)

print(out.groupby(["split", "label"]).size().unstack())