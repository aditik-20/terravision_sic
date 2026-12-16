"""Smoke tests using the original ten-class model and uploaded EuroSAT tiles."""

from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
import rasterio
from rasterio.transform import from_origin
from inference import CLASS_NAMES, predict, load_network, resize, gradcam
from batch_processing.dataset_analyzer import process_image_batch
from geospatial.analyzer import analyze_geotiff, export_results
from PIL import Image
import numpy as np

if __name__ == "__main__":
    net = load_network()
    uploads = []
    for path in sorted(Path("test_images").glob("*.jpg")):
        f = BytesIO(path.read_bytes())
        f.name = path.name
        uploads.append(f)
    bad = BytesIO(b"invalid")
    bad.name = "bad.jpg"
    results, failed = process_image_batch(uploads + [bad], net, batch_size=8)
    assert len(results) == len(uploads) and len(failed) == 1
    x = resize(Image.open(uploads[0]))
    p = predict(net, x[None])[0]
    assert CLASS_NAMES[p.argmax()] == results.iloc[0].Predicted_Class
    assert np.isclose(p.max(), results.iloc[0].Confidence, atol=1e-4)
    cam = gradcam(net, x, p.argmax())
    assert cam.shape == (7, 7) and np.isfinite(cam).all()
    print("Batch, single, corrupt file and Grad-CAM passed", len(results))
    with TemporaryDirectory() as d:
        path = Path(d) / "grid.tif"
        data = np.full((3, 65, 81), 100, dtype=np.uint16)
        data[:, 0:64, 0:64] = 0
        data[0, 64, 80] = 0
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=81,
            height=65,
            count=3,
            dtype="uint16",
            nodata=0,
            transform=from_origin(400000, 5300000, 20, 30),
            crs="EPSG:32631",
        ) as dst:
            dst.write(data)
        try:
            analyze_geotiff(path, net)
        except ValueError as exc:
            assert "RGB order" in str(exc)
        else:
            raise AssertionError("Missing bands silently accepted")
        result = analyze_geotiff(path, net, bands=[1, 2, 3], batch_size=2)
        labels, scores, summary, meta, _ = result
        assert meta["patch_count"] == 3 and meta["valid_pixel_count"] == 65 * 81 - 4097
        assert np.isclose(
            sum(x["Area_km2"] for x in summary), meta["valid_pixel_count"] * 600 / 1e6
        )
        paths = export_results(*result, output_dir=d)
        with rasterio.open(paths["scores"]) as out:
            assert (out.read(1) == -1).sum() == 4097
        print("Masks, edges, dynamic area, missing bands and confidence raster passed")
