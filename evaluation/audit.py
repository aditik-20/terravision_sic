"""Audit the supplied split for exact file overlap and report score reliability."""

from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "evaluation/results"
df = pd.read_csv(out / "evaluation_results.csv")
test = set(df.Filename)
groups = defaultdict(list)
for f in (root / "EuroSAT_RGB").glob("*/*.jpg"):
    groups[sha256(f.read_bytes()).hexdigest()].append(
        f.relative_to(root / "EuroSAT_RGB").as_posix()
    )
assert test.issubset({file for files in groups.values() for file in files})
overlap = [g for g in groups.values() if test.intersection(g) and set(g) - test]
bins = np.linspace(0, 1, 11)
scores = df.groupby(
    pd.cut(df.Confidence, bins, include_lowest=True), observed=True
).agg(
    Count=("Correct", "size"),
    Accuracy=("Correct", "mean"),
    Mean_score=("Confidence", "mean"),
)
scores.to_csv(out / "reliability.csv")
ece = ((scores.Accuracy - scores.Mean_score).abs() * scores.Count).sum() / len(df)
summary = f"""EuroSAT RGB audit
Total JPG files {sum(map(len,groups.values()))}
Unique file hashes {len(groups)}
Identical file groups spanning the test split and the remaining images {len(overlap)}
Correct {df.Correct.sum()} of {len(df)}
Mean top-class score {df.Confidence.mean():.6f}
Expected calibration error (10 equal-width bins) {ece:.6f}
Model SHA256 {sha256((root/'models/terravision_resnet50.keras').read_bytes()).hexdigest()}
Exact file comparison cannot detect spatial overlap or near duplicates.
"""
print(summary)
(out / "audit.txt").write_text(summary)
