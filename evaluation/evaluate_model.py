import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import CLASS_NAMES, resize, predict, load_network, ROOT

os.chdir(ROOT)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from PIL import Image

# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_DIR = "evaluation/results"

BATCH_SIZE = 16


os.makedirs(OUTPUT_DIR, exist_ok=True)
model = load_network()
df = pd.read_csv("evaluation/test_split.csv")
assert len(df) == df.Filename.nunique() == 2700
assert all(Path(n).parent.name == c for n, c in zip(df.Filename, df.Actual_Class))
y_true = df.Actual_Class.map(CLASS_NAMES.index).to_numpy()
preds = []
for start in range(0, len(df), BATCH_SIZE):
    batch = []
    for name in df.Filename.iloc[start : start + BATCH_SIZE]:
        with Image.open(ROOT / "EuroSAT_RGB" / name) as im:
            batch.append(resize(im))
    preds.append(predict(model, np.stack(batch)))
    print(start + len(batch), flush=True)
all_probabilities = np.concatenate(preds)
y_pred = all_probabilities.argmax(1)
accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(y_true, y_pred, average="macro", zero_division=0)

recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

metrics = {
    "test_images": len(y_true),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1_score": float(f1),
}

print("\n========== TERRAVISION RESULTS ==========")

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value * 100:.2f}%")
    else:
        print(f"{key}: {value}")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
)

plt.title("TerraVision - EuroSAT Test Confusion Matrix")

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)

plt.close()


# ==========================================
# SAVE METRICS
# ==========================================

with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as file:

    json.dump(metrics, file, indent=4)


# ==========================================
# SAVE IMAGE-WISE PREDICTIONS
# ==========================================

results_df = pd.DataFrame(
    {
        "Filename": df.Filename,
        "Actual_Class": [CLASS_NAMES[i] for i in y_true],
        "Predicted_Class": [CLASS_NAMES[i] for i in y_pred],
        "Confidence": np.max(all_probabilities, axis=1),
        "Correct": y_true == y_pred,
    }
)

results_df.to_csv(os.path.join(OUTPUT_DIR, "evaluation_results.csv"), index=False)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\nEvaluation completed successfully!")

print("\nResults saved in:", OUTPUT_DIR)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_DIR):
    print("-", filename)
