"""Check data/splits.csv against NLM's official patient-to-cell mapping.

    uv run python -m src.check_patients
"""
import re
from pathlib import Path

import pandas as pd

official = {}  # (label, filename) -> NLM patient ID
for label, name in ((1, "parasitized"), (0, "uninfected")):
    for line in Path(f"data/patientid_cellmapping_{name}.csv").read_text().splitlines():
        patient_id = line.split(",", 1)[0]
        for filename in re.findall(r"'([^']+\.png)'", line):
            official[(label, filename)] = patient_id

df = pd.read_csv("data/splits.csv")
df["official"] = [official.get((label, Path(path).name)) for label, path in zip(df.label, df.path)]
matched = df.dropna(subset=["official"])
print(f"matched {len(matched)} of {len(df)} images, {matched.official.nunique()} official IDs")

missing = df[df.official.isna()]
if len(missing):
    print("\nUnmatched images by inferred patient and split:")
    print(missing.groupby(["patient", "split"]).size().head(20).to_string())


def report(group: str, other: str, title: str) -> None:
    n = matched.groupby(group)[other].nunique()
    bad = n[n > 1].index
    print(f"\n{title}: {len(bad)}")
    if len(bad):
        print(matched[matched[group].isin(bad)].groupby([group, other]).size().head(40).to_string())


report("official", "split", "Official IDs in more than one split (leakage)")
report("official", "patient", "Official IDs split across several inferred patients")
report("patient", "official", "Inferred patients covering several official IDs")
