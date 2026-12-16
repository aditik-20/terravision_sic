"""Compare independently labelled dominant land cover against held-out scene predictions."""

from pathlib import Path
import argparse
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import json


def validate(scene, annotations):
    truth = pd.read_csv(annotations).dropna(subset=["Actual_Class"])
    keys = ["Row", "Column"]
    if truth.empty or truth.duplicated(keys).any():
        raise ValueError("Provide one independent dominant class per labelled patch.")
    for folder in sorted(scene.iterdir()):
        if not (folder / "settings.json").exists():
            continue
        names = json.loads((folder / "settings.json").read_text())["class_names"]
        if not truth.Actual_Class.isin(names).all():
            raise ValueError(f"Expected labels from {names}")
        predicted = pd.read_csv(folder / "terravision_patch_predictions.csv")
        df = truth[keys + ["Actual_Class"]].merge(
            predicted, on=keys, validate="one_to_one"
        )
        if len(df) != len(truth):
            raise ValueError("Reference locations missing from prediction grid")
        y, p = df.Actual_Class, df.Predicted_Class
        print(folder, len(df), "patch accuracy", (y == p).mean())
        pd.DataFrame(
            classification_report(y, p, output_dict=True, zero_division=0)
        ).T.to_csv(folder / "validation.csv")
        pd.DataFrame(
            confusion_matrix(y, p, labels=names), index=names, columns=names
        ).to_csv(folder / "validation_matrix.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    validate(args.scene, args.annotations)
