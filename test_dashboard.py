from streamlit.testing.v1 import AppTest
from pathlib import Path


def check(app):
    assert not app.exception and not app.error, (app.exception, app.error)


if __name__ == "__main__":
    app = AppTest.from_file("app.py", default_timeout=100).run()
    check(app)
    app.button[0].click().run()
    check(app)
    assert app.radio[0].value == "Classify"
    for page in app.radio[0].options:
        app.radio[0].set_value(page).run()
        check(app)
        print("OK", page)
    pics = [
        (p.name, p.read_bytes(), "image/jpeg")
        for p in sorted(Path("test_images").glob("*.jpg"))[:2]
    ]
    for page, files in [("Classify", pics[0]), ("Batch Analysis", pics)]:
        app.radio[0].set_value(page).run()
        app.file_uploader[0].set_value(files).run()
        app.button[0].click().run()
        check(app)
        assert app.get("download_button")
        print("Upload OK", page)
    import rasterio
    from rasterio.io import MemoryFile

    with rasterio.open(
        "data/geospatial/sentinel2_small.tif"
    ) as src, MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=128,
            height=128,
            count=3,
            crs=src.crs,
            transform=src.transform,
            dtype="uint16",
        ) as dst:
            dst.write(src.read([3, 2, 1], window=((0, 128), (0, 128))))
            dst.descriptions = ("red", "green", "blue")
        app.radio[0].set_value("Geospatial Analysis").run()
        app.file_uploader[0].set_value(("crop.tif", mem.read(), "image/tiff")).run()
        check(app)
        app.selectbox[-1].set_value("dn").run()
        app.button[0].click().run()
        check(app)
        assert len(app.get("download_button")) == 8
        print("GeoTIFF upload OK")
