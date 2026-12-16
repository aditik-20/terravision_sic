"""Run from project root. These settings are hypotheses for sensitivity testing."""

from inference import load_network
from geospatial.analyzer import analyze_geotiff, export_results
from pathlib import Path
import numpy as np, pandas as pd, rasterio

if __name__ == "__main__":
    net = load_network()
    for file in sorted(Path("data/geospatial").glob("*.tif")):
        maps = {}
        folder = Path("outputs") / file.stem
        for mode in ("percentile", "linear", "dn"):
            result = analyze_geotiff(
                file, net, bands=[3, 2, 1] if file.stem == "sample" else None, mode=mode
            )
            labels, scores, summary, meta, profile = result
            paths = export_results(*result, output_dir=folder / mode)
            with rasterio.open(paths["geotiff"]) as ds:
                assert ds.transform == profile["transform"] and ds.crs == profile["crs"]
                assert np.array_equal(ds.read(1), labels)
            assert np.isclose(
                sum(x["Area_km2"] for x in summary), meta["valid_pixel_count"] * 0.0001
            )
            assert len(pd.read_csv(paths["patch_predictions"])) == meta["patch_count"]
            maps[mode] = pd.read_csv(paths["patch_predictions"]).Predicted_Class
            print(file, mode, meta, flush=True)
        frame = pd.DataFrame(maps)
        frame["disagreement"] = frame.nunique(axis=1) > 1
        ref = pd.read_csv(paths["patch_predictions"])[
            ["Row", "Column", "Center_X", "Center_Y"]
        ].copy()
        ref["Actual_Class"] = ""
        ref.to_csv(folder / "blank_reference.csv", index=False)
        frame.to_csv(folder / "sensitivity.csv", index_label="zero_based_patch")
        print(file, frame.disagreement.mean(), flush=True)
