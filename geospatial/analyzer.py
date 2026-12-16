import os
import csv

import numpy as np
import rasterio

from rasterio.transform import xy
from PIL import Image
from pyproj import CRS

import re
import json
import tensorflow as tf
from inference import CLASS_NAMES, predict

CLASS_COLORS = {
    "AnnualCrop": (255, 215, 0),
    "Forest": (34, 139, 34),
    "HerbaceousVegetation": (144, 238, 144),
    "Highway": (128, 128, 128),
    "Industrial": (255, 140, 0),
    "Pasture": (154, 205, 50),
    "PermanentCrop": (218, 165, 32),
    "Residential": (220, 20, 60),
    "River": (30, 144, 255),
    "SeaLake": (0, 0, 139),
}

NODATA_CLASS = 255
LOW_CONFIDENCE_THRESHOLD = 0.60


# ============================================================
# RGB BAND IDENTIFICATION
# ============================================================


def find_rgb_bands(src):
    """Return unambiguous RGB indexes, never infer order from band count."""
    choices = []
    for names in (src.descriptions, [x.name for x in src.colorinterp]):
        groups = [
            [
                i
                for i, text in enumerate(names, 1)
                if re.fullmatch(pattern, (text or "").strip().lower())
            ]
            for pattern in ("red|b04", "green|b03", "blue|b02")
        ]
        if all(len(group) == 1 for group in groups):
            choices.append(tuple(group[0] for group in groups))
    if len(set(choices)) != 1:
        raise ValueError("RGB order missing or ambiguous. Select three bands manually.")
    return list(choices[0])


def normalize_rgb(rgb, valid, mode):
    out = np.zeros(rgb.shape, dtype=np.uint8)
    values = rgb[valid]
    if mode == "percentile":
        low, high = np.percentile(values, [2, 98], axis=0)
        if (high <= low).any():
            raise ValueError("Flat RGB channel. Choose an explicit scale.")
        values = (values - low) / (high - low)
    else:
        maximum = {"byte": 255, "reflectance": 0.3, "dn": 3000, "linear": 10000}[mode]
        if mode == "byte" and (values.min() < 0 or values.max() > 255):
            raise ValueError("Values outside 0–255. Check scaling.")
        if mode == "reflectance" and values.max() > 2:
            raise ValueError("Expected reflectance after scale and offset.")
        values = values / maximum
    out[valid] = (np.clip(values, 0, 1) * 255).astype(np.uint8)
    return out


def calculate_pixel_area_m2(transform, crs, width, height):
    """
    Calculate average pixel area in square metres.

    Projected CRS:
        Uses affine determinant and CRS unit conversion.

    Geographic CRS:
        Uses geodesic area of the complete raster footprint
        divided by the number of pixels.

    Geographic pixel area is an average approximation because
    ground area varies with latitude.
    """

    if crs is None:
        raise ValueError(
            "This GeoTIFF has no CRS. " "Cannot calculate reliable geographic area."
        )

    parsed_crs = CRS.from_user_input(crs)

    if parsed_crs.is_projected:

        axis_info = parsed_crs.axis_info

        if not axis_info:
            raise ValueError("Could not determine the projected CRS units.")

        unit_factor = axis_info[0].unit_conversion_factor

        if unit_factor is None:
            raise ValueError("Could not convert CRS units into metres.")

        pixel_area = abs(transform.a * transform.e - transform.b * transform.d)

        return float(pixel_area * (unit_factor**2))

    if parsed_crs.is_geographic:

        geod = parsed_crs.get_geod()

        corners = [
            transform * (0, 0),
            transform * (width, 0),
            transform * (width, height),
            transform * (0, height),
        ]

        longitudes = [point[0] for point in corners]

        latitudes = [point[1] for point in corners]

        total_area, _ = geod.polygon_area_perimeter(longitudes, latitudes)

        return float(abs(total_area) / (width * height))

    raise ValueError("Unsupported CRS type for area calculation.")


# ============================================================
# GEO TIFF ANALYSIS
# ============================================================


def analyze_geotiff(
    file_path,
    model,
    patch_size=64,
    batch_size=16,
    *,
    bands=None,
    mode="byte",
    preview=None,
    mask_zeros=False,
):
    """
    Classify a GeoTIFF using non-overlapping patches.

    Each patch receives one ResNet50 prediction.
    That prediction is assigned to the valid pixels
    inside the patch.

    This is patch-based classification, not semantic
    segmentation.
    """

    if patch_size <= 0 or batch_size <= 0:
        raise ValueError("patch_size and batch_size must be positive.")

    # --------------------------------------------------------
    # READ TIFF
    # --------------------------------------------------------

    with rasterio.open(file_path) as src:

        if src.count < 3:
            raise ValueError("The GeoTIFF must contain at least 3 bands.")

        height = src.height
        width = src.width

        if height == 0 or width == 0:
            raise ValueError("The TIFF has invalid dimensions.")

        if height * width > 16_000_000:
            raise ValueError("Crop rasters larger than 16 megapixels before uploading.")
        rgb_bands = list(bands) if bands is not None else find_rgb_bands(src)
        if (
            len(rgb_bands) != 3
            or len(set(rgb_bands)) != 3
            or min(rgb_bands) < 1
            or max(rgb_bands) > src.count
        ):
            raise ValueError("Choose distinct, valid red, green and blue bands.")
        if mode in ("dn", "linear") and any(
            (src.scales[i - 1], src.offsets[i - 1]) != (1, 0) for i in rgb_bands
        ):
            raise ValueError("Scaling metadata present. Select a post-scale mode.")

        # Read selected RGB bands as masked arrays.
        masked_rgb = src.read(indexes=rgb_bands, masked=True)

        # IMPORTANT:
        # Convert uint16 to float32 BEFORE filling masked
        # pixels with NaN. This fixes the uint16/NaN error.
        rgb_float = np.moveaxis(masked_rgb.astype(np.float32).filled(np.nan), 0, -1)

        # Combine masks from all selected bands.
        invalid_mask = np.any(np.ma.getmaskarray(masked_rgb), axis=0)

        # Exclude NaN and infinity.
        invalid_mask |= ~np.all(np.isfinite(rgb_float), axis=2)

        if mask_zeros:
            invalid_mask |= (rgb_float == 0).all(axis=2)
        valid_mask = ~invalid_mask

        if not np.any(valid_mask):
            raise ValueError("The GeoTIFF contains no valid RGB pixels.")

        # Apply band scale and offset metadata.
        for channel, band_index in enumerate(rgb_bands):

            scale = src.scales[band_index - 1]
            offset = src.offsets[band_index - 1]

            if scale is None:
                scale = 1.0

            if offset is None:
                offset = 0.0

            if scale != 1.0 or offset != 0.0:

                rgb_float[:, :, channel] = rgb_float[:, :, channel] * scale + offset

        # Recheck values after scale and offset.
        valid_mask &= np.all(np.isfinite(rgb_float), axis=2)

        if not np.any(valid_mask):
            raise ValueError(
                "No valid RGB pixels remain after applying " "band scale and offset."
            )

        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs

        pixel_area_m2 = calculate_pixel_area_m2(transform, crs, width, height)

    # --------------------------------------------------------
    # NORMALIZE RGB
    # --------------------------------------------------------

    if not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise ValueError("Invalid raster transform.")
    rgb = normalize_rgb(rgb_float, valid_mask, mode)
    del masked_rgb, rgb_float, invalid_mask
    if preview is not None:
        preview(rgb)
    class_map = np.full((height, width), NODATA_CLASS, np.uint8)
    confidence_map = np.zeros((height, width), np.float32)
    pending, regions = [], []
    patch_count = 0

    def flush():
        if not pending:
            return
        batch = tf.image.resize(np.stack(pending), (224, 224))
        for region, probs in zip(regions, predict(model, batch)):
            mask = valid_mask[region]
            class_map[region][mask] = probs.argmax()
            confidence_map[region][mask] = probs.max()
        pending.clear()
        regions.clear()

    for y in range(0, height, patch_size):
        for x in range(0, width, patch_size):
            region = np.s_[y : y + patch_size, x : x + patch_size]
            mask = valid_mask[region]
            if not mask.any():
                continue
            tile = rgb[region].copy()
            # Fill missing context without adding it to reported coverage.
            if not mask.all():
                tile[~mask] = np.median(tile[mask], axis=0)
            h, w = mask.shape
            pending.append(
                np.pad(
                    tile,
                    ((0, patch_size - h), (0, patch_size - w), (0, 0)),
                    mode="symmetric",
                )
            )
            regions.append(region)
            patch_count += 1
            if len(pending) == batch_size:
                flush()
    flush()

    # --------------------------------------------------------
    # AREA SUMMARY
    # --------------------------------------------------------

    valid_pixels = class_map != NODATA_CLASS

    valid_pixel_count = int(np.sum(valid_pixels))

    if valid_pixel_count == 0:
        raise ValueError("Classification produced no valid pixels.")

    area_summary = []

    for class_id, class_name in enumerate(CLASS_NAMES):

        count = int(np.sum(class_map == class_id))

        area_m2 = count * pixel_area_m2

        area_summary.append(
            {
                "Class": class_name,
                "Pixels": count,
                "Area_ha": area_m2 / 10000.0,
                "Area_km2": area_m2 / 1000000.0,
                "Percentage": (count / valid_pixel_count * 100.0),
            }
        )

    # --------------------------------------------------------
    # CONFIDENCE METRICS
    # --------------------------------------------------------

    low_confidence_pixels = int(
        np.sum((confidence_map < LOW_CONFIDENCE_THRESHOLD) & valid_pixels)
    )

    mean_confidence = float(confidence_map[valid_pixels].mean())

    low_confidence_percentage = low_confidence_pixels / valid_pixel_count * 100.0

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata = {
        "width": width,
        "height": height,
        "crs": str(crs),
        "pixel_area_m2": pixel_area_m2,
        "patch_count": patch_count,
        "patch_size": patch_size,
        "scaling": mode,
        "mask_zeros": mask_zeros,
        "area_basis": (
            "Mean geodesic footprint per pixel"
            if crs.is_geographic
            else "Projected grid area"
        ),
        "class_names": CLASS_NAMES,
        "valid_pixel_count": valid_pixel_count,
        "mean_confidence": mean_confidence,
        "low_confidence_pixels": low_confidence_pixels,
        "low_confidence_percentage": low_confidence_percentage,
        "rgb_bands": rgb_bands,
    }

    return (class_map, confidence_map, area_summary, metadata, profile)


# ============================================================
# EXPORT RESULTS
# ============================================================


def export_results(
    class_map,
    confidence_map,
    area_summary,
    metadata,
    profile,
    output_dir="outputs",
    patch_size=64,
):
    """
    Export:
    1. Classified GeoTIFF.
    2. Land-cover colour map.
    3. Confidence map.
    4. Low-confidence map.
    5. Area summary CSV.
    6. Patch prediction CSV.
    """

    os.makedirs(output_dir, exist_ok=True)

    height, width = class_map.shape

    # --------------------------------------------------------
    # 1. CLASSIFIED GEOTIFF
    # --------------------------------------------------------

    patch_size = metadata["patch_size"]
    output_profile = dict(
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        crs=profile["crs"],
        transform=profile["transform"],
        dtype="uint8",
        nodata=NODATA_CLASS,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    meta_path = os.path.join(output_dir, "settings.json")
    with open(meta_path, "w") as file:
        json.dump(metadata, file, indent=2)
    score_path = os.path.join(output_dir, "confidence.tif")
    with rasterio.open(
        score_path, "w", **dict(output_profile, dtype="float32", nodata=-1)
    ) as dst:
        dst.write(np.where(class_map == 255, -1, confidence_map).astype("float32"), 1)
    tif_path = os.path.join(output_dir, "terravision_landcover.tif")

    with rasterio.open(tif_path, "w", **output_profile) as dst:

        dst.write(class_map.astype(np.uint8), 1)

    # --------------------------------------------------------
    # 2. LAND-COVER COLOUR MAP
    # --------------------------------------------------------

    color_map = np.zeros((height, width, 3), dtype=np.uint8)

    for class_id, class_name in enumerate(CLASS_NAMES):

        color_map[class_map == class_id] = CLASS_COLORS[class_name]

    landcover_path = os.path.join(output_dir, "terravision_landcover_map.png")

    Image.fromarray(color_map).save(landcover_path)

    # --------------------------------------------------------
    # 3. CONFIDENCE MAP
    # --------------------------------------------------------

    valid = class_map != NODATA_CLASS

    confidence_visual = np.clip(confidence_map * 255.0, 0, 255).astype(np.uint8)

    confidence_visual[~valid] = 0

    confidence_path = os.path.join(output_dir, "terravision_confidence_map.png")

    Image.fromarray(confidence_visual).save(confidence_path)

    # --------------------------------------------------------
    # 4. LOW-CONFIDENCE MAP
    # --------------------------------------------------------

    low_confidence = (confidence_map < LOW_CONFIDENCE_THRESHOLD) & valid

    low_map = np.zeros((height, width, 3), dtype=np.uint8)

    low_map[valid & ~low_confidence] = (40, 150, 80)

    low_map[low_confidence] = (255, 40, 40)

    low_path = os.path.join(output_dir, "terravision_low_confidence_map.png")

    Image.fromarray(low_map).save(low_path)

    # --------------------------------------------------------
    # 5. AREA SUMMARY CSV
    # --------------------------------------------------------

    area_path = os.path.join(output_dir, "terravision_area_summary.csv")

    with open(area_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f, fieldnames=["Class", "Pixels", "Area_ha", "Area_km2", "Percentage"]
        )

        writer.writeheader()
        writer.writerows(area_summary)

    # --------------------------------------------------------
    # 6. PATCH PREDICTIONS CSV
    # --------------------------------------------------------

    patch_path = os.path.join(output_dir, "terravision_patch_predictions.csv")

    with open(patch_path, "w", newline="", encoding="utf-8") as f:

        fieldnames = [
            "Patch_ID",
            "Row",
            "Column",
            "Predicted_Class",
            "Predicted_Index",
            "Confidence",
            "Center_X",
            "Center_Y",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()

        patch_id = 0

        for y in range(0, height, patch_size):

            for x in range(0, width, patch_size):

                valid_h = min(patch_size, height - y)

                valid_w = min(patch_size, width - x)

                patch_classes = class_map[y : y + valid_h, x : x + valid_w]

                patch_confidence = confidence_map[y : y + valid_h, x : x + valid_w]

                patch_valid = patch_classes != NODATA_CLASS

                if not patch_valid.any():
                    continue

                # Majority predicted class in this patch.
                class_counts = np.bincount(
                    patch_classes[patch_valid].astype(int), minlength=len(CLASS_NAMES)
                )

                class_id = int(np.argmax(class_counts))

                mean_confidence = float(patch_confidence[patch_valid].mean())

                # Centre of the valid patch footprint.
                center_row = y + (valid_h - 1) / 2.0
                center_col = x + (valid_w - 1) / 2.0

                center_x, center_y = xy(profile["transform"], center_row, center_col)

                writer.writerow(
                    {
                        "Patch_ID": patch_id,
                        "Row": y,
                        "Column": x,
                        "Predicted_Class": CLASS_NAMES[class_id],
                        "Predicted_Index": class_id,
                        "Confidence": round(mean_confidence, 4),
                        "Center_X": center_x,
                        "Center_Y": center_y,
                    }
                )

                patch_id += 1

    # --------------------------------------------------------
    # RETURN OUTPUT PATHS
    # --------------------------------------------------------

    output_files = {
        "geotiff": tif_path,
        "settings": meta_path,
        "scores": score_path,
        "landcover_map": landcover_path,
        "confidence_map": confidence_path,
        "low_confidence_map": low_path,
        "area_summary": area_path,
        "patch_predictions": patch_path,
    }

    print("\nTerraVision exports completed.")

    for path in output_files.values():
        print("Saved:", path)

    return output_files
