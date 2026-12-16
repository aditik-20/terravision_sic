import os
import json
import tempfile
import hashlib

import rasterio
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from PIL import Image

from batch_processing.dataset_analyzer import process_image_batch

from geospatial.analyzer import (
    analyze_geotiff,
    export_results,
    CLASS_COLORS,
    find_rgb_bands,
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TerraVision",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# CLASS NAMES AND COLORS
# ============================================================

from inference import CLASS_NAMES as class_names, resize, predict, load_network, gradcam
from PIL import ImageOps
from pathlib import Path
from rasterio.io import MemoryFile

if isinstance(CLASS_COLORS, dict):

    CLASS_COLORS_HEX = {
        name: "#{:02x}{:02x}{:02x}".format(*CLASS_COLORS[name])
        for name in class_names
        if name in CLASS_COLORS
    }

else:

    CLASS_COLORS_HEX = {
        name: "#{:02x}{:02x}{:02x}".format(*rgb)
        for name, rgb in zip(class_names, CLASS_COLORS)
    }


# ============================================================
# LOAD MODEL
# ============================================================


@st.cache_resource
def load_model():

    model_path = "models/terravision_resnet50.keras"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    return load_network()


try:
    model = load_model()

except Exception as e:

    st.error(f"Unable to load TerraVision model: {e}")
    st.stop()


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

.stApp {
    background:
        radial-gradient(circle at 80% 0%, #123447 0%, transparent 35%),
        linear-gradient(135deg, #061321, #0a1928, #07111d);
    color: #f1f5f9;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #f1f5f9;
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: 1px;
}

.brand span {
    color: #36d6b0;
}

.subtitle {
    color: #91a9bb;
    font-size: 13px;
    letter-spacing: 2px;
}

.hero {
    padding: 42px;
    border-radius: 20px;
    background: linear-gradient(
        110deg,
        rgba(13, 43, 62, 0.95),
        rgba(10, 76, 76, 0.65),
        rgba(8, 25, 43, 0.95)
    );
    border: 1px solid #24505b;
    margin-top: 20px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero-description {
    color: #b8cbd8;
    font-size: 17px;
}

.metric-card {
    background: #10263a;
    border: 1px solid #244257;
    border-radius: 15px;
    padding: 22px;
}

.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #36d6b0;
}

.metric-label {
    color: #a9bdcc;
    font-size: 14px;
}

.result-card {
    background: #102a3b;
    border: 1px solid #28766e;
    padding: 25px;
    border-radius: 16px;
}

.result-class {
    font-size: 30px;
    font-weight: 700;
    color: #36d6b0;
}

div.stButton > button {
    background: linear-gradient(90deg, #10a987, #087f82);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background: #0b927d;
    color: white;
    border: none;
}

.stRadio > div {
    gap: 12px;
}

.stRadio label {
    color: #c5d4df !important;
}

[data-testid="stFileUploader"] {
    background: #10263a;
    border: 1px dashed #3b7180;
    border-radius: 14px;
    padding: 15px;
}

hr {
    border-color: #234052;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# TOP NAVIGATION
# ============================================================

page_options = [
    "Overview",
    "Classify",
    "Batch Analysis",
    "Geospatial Analysis",
    "Land Cover",
    "Performance",
    "About",
]

if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "Overview"

col1, col2 = st.columns([1, 3])

with col1:

    st.markdown(
        '<div class="brand">TERRA<span>VISION</span></div>'
        '<div class="subtitle">SATELLITE INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

with col2:

    page = st.radio(
        "Navigation",
        page_options,
        horizontal=True,
        label_visibility="collapsed",
        key="selected_page",
    )

st.divider()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown(
        """
    <div class="hero">
        <div class="hero-title">
            Satellite Image Intelligence
        </div>
        <div class="hero-description">
            Discover land-cover patterns through deep learning.
            Upload an image and let TerraVision analyze it.
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            """
        <div class="metric-card">
            <div class="metric-value">27,000</div>
            <div class="metric-label">EuroSAT RGB images · 18,900 used for training</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            """
        <div class="metric-card">
            <div class="metric-value">10</div>
            <div class="metric-label">Land Cover Categories</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col3:

        st.markdown(
            """
        <div class="metric-card">
            <div class="metric-value">ResNet50</div>
            <div class="metric-label">Deep Learning Architecture</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.write("")

    st.subheader("Start Image Analysis")

    st.write(
        "Identify forests, agricultural regions, residential areas, "
        "water bodies and other land-cover categories."
    )

    def open_classifier():
        st.session_state["selected_page"] = "Classify"

    st.button("Go to Image Classification", on_click=open_classifier)


# ============================================================
# IMAGE CLASSIFICATION
# ============================================================

elif page == "Classify":

    st.title("Image Classification")

    st.caption("Upload a satellite image for land-cover identification.")

    uploaded_file = st.file_uploader(
        "Choose a satellite image",
        type=["jpg", "jpeg", "png"],
        key="single_image_upload",
    )

    if uploaded_file:

        try:

            image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")

            st.write("### Uploaded Image")

            st.image(image, caption="Satellite image", width=650)

            st.caption(
                f"Original resolution: " f"{image.width} × {image.height} pixels"
            )

            if st.button("Analyze Image", key="analyze_single"):

                with st.spinner("Analyzing satellite image..."):

                    resized = resize(image)
                    prediction = predict(model, resized[None])[0]
                    index = int(np.argmax(prediction))
                    confidence = float(prediction[index])

                st.write("")

                st.subheader("Classification Result")

                st.markdown(
                    f"""
                <div class="result-card">
                    <div style="color:#a9bdcc;font-size:14px;">
                        PREDICTED LAND COVER
                    </div>
                    <div class="result-class">
                        {class_names[index]}
                    </div>
                    <div style="color:#d0e0e8;">
                        Confidence: {confidence * 100:.2f}%
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                st.write("")

                st.caption(
                    "Scores measure model confidence. Use EuroSAT-like satellite tiles."
                )
                if confidence < 0.6:
                    st.warning("Below 60% confidence. Review this tile.")
                st.download_button(
                    "Download class scores",
                    pd.DataFrame({"Class": class_names, "Score": prediction}).to_csv(
                        index=False
                    ),
                    "scores.csv",
                    "text/csv",
                    on_click="ignore",
                )
                heat = gradcam(model, resized, index)
                intensity = np.asarray(Image.fromarray(heat).resize((224, 224)))[
                    :, :, None
                ].clip(0, 1)
                overlay = (
                    resized * (1 - 0.6 * intensity)
                    + np.array([255, 64, 0]) * 0.6 * intensity
                )
                st.image(
                    overlay.astype(np.uint8),
                    width=340,
                    caption="Grad-CAM · Warm regions contributed to the predicted class. This is a coarse explanation.",
                )
                st.subheader("Class Probabilities")

                sorted_indices = np.argsort(prediction)[::-1]

                for i in sorted_indices:

                    score = float(prediction[i])

                    st.write(f"**{class_names[i]}** — {score * 100:.2f}%")

                    st.progress(score)

        except Exception as e:

            st.error(f"Image classification failed: {e}")


# ============================================================
# BATCH IMAGE ANALYSIS
# ============================================================

elif page == "Batch Analysis":

    st.title("Batch Satellite Image Analysis")

    st.caption(
        "Upload satellite images or a folder "
        "and classify them automatically using ResNet50."
    )

    st.info(
        "Supported formats: JPG, JPEG, PNG. "
        "Each image receives an independent land-cover prediction."
    )

    folder_mode = st.checkbox("Upload an entire folder")
    uploaded_files = st.file_uploader(
        "Choose satellite images or a folder",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files="directory" if folder_mode else True,
        key="batch_folder_upload",
    )

    signature = [(f.name, f.file_id) for f in uploaded_files]
    if st.session_state.get("batch_signature") != signature:
        st.session_state["batch_signature"] = signature
        st.session_state.pop("batch_predictions", None)
    if uploaded_files:

        st.success(f"{len(uploaded_files)} files selected.")

        if st.button("Start Batch Analysis", key="start_batch"):

            try:

                with st.spinner("Processing satellite images in batches..."):

                    predictions_df, skipped_files = process_image_batch(
                        uploaded_files, model, batch_size=32
                    )

                    if not predictions_df.empty:
                        st.session_state["batch_predictions"] = predictions_df

                        st.session_state["batch_skipped"] = skipped_files

                    else:

                        st.session_state.pop("batch_predictions", None)

                        st.session_state["batch_skipped"] = skipped_files

                        st.warning("No images could be processed.")

            except Exception as e:

                st.error(f"Batch processing failed: {e}")

    # ========================================================
    # DISPLAY BATCH RESULTS
    # ========================================================

    if "batch_predictions" in st.session_state:

        df = st.session_state["batch_predictions"]

        skipped = st.session_state.get("batch_skipped", [])

        st.divider()

        st.subheader("Batch Analysis Results")
        st.caption(f"{int(df.Low_Confidence.sum())} images below 60% confidence")

        total = len(df)

        average_confidence = df["Confidence"].mean() * 100 if total > 0 else 0

        high_confidence = (df["Confidence"] >= 0.80).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Images Classified", total)

        col2.metric("Average Confidence", f"{average_confidence:.2f}%")

        col3.metric("High Confidence Predictions", int(high_confidence))

        col4.metric("Skipped Images", len(skipped))

        # ----------------------------------------------------
        # LAND-COVER DISTRIBUTION
        # ----------------------------------------------------

        st.divider()

        st.subheader("Land-Cover Distribution")

        distribution = (
            df["Predicted_Class"]
            .value_counts()
            .rename_axis("Class")
            .reset_index(name="Image_Count")
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                distribution.sort_values("Image_Count", ascending=True),
                x="Image_Count",
                y="Class",
                orientation="h",
                title="Images by Predicted Class",
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX,
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=450,
                showlegend=False,
                xaxis_title="Number of Images",
                yaxis_title="",
            )

            st.plotly_chart(fig, width="stretch")

        with col2:

            fig = px.pie(
                distribution,
                names="Class",
                values="Image_Count",
                title="Class Composition",
                hole=0.45,
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX,
            )

            fig.update_traces(textposition="inside", textinfo="percent+label")

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=450,
            )

            st.plotly_chart(fig, width="stretch")

        # ----------------------------------------------------
        # INDIVIDUAL IMAGE PREDICTIONS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Individual Image Predictions")

        display_df = df.copy()

        for column in ["Confidence", "Top_2_Confidence", "Top_3_Confidence"]:

            if column in display_df.columns:

                display_df[column] = (display_df[column] * 100).round(2)

        st.dataframe(display_df, width="stretch", hide_index=True)

        # ----------------------------------------------------
        # DOWNLOAD REPORTS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Download Batch Reports")

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download Complete Prediction Report",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="terravision_batch_predictions.csv",
                mime="text/csv",
            )

        with col2:

            st.download_button(
                "Download Class Distribution",
                data=distribution.to_csv(index=False).encode("utf-8"),
                file_name="terravision_class_distribution.csv",
                mime="text/csv",
            )

        # ----------------------------------------------------
        # SKIPPED FILES
        # ----------------------------------------------------

        if skipped:

            with st.expander("View Skipped Files"):

                st.dataframe(pd.DataFrame(skipped), width="stretch", hide_index=True)

        st.caption(
            "Predictions are image-level classifications. "
            "Confidence represents the model's output probability, "
            "not independently verified classification accuracy."
        )


# ============================================================
# GEOSPATIAL ANALYSIS
# ============================================================

elif page == "Geospatial Analysis":

    st.title("Geospatial Analysis")

    st.caption("Upload a GeoTIFF to estimate land cover in 64 × 64 patches. For best results, use 10 m imagery.")

    uploaded_tif = st.file_uploader(
        "Upload satellite GeoTIFF", type=["tif", "tiff"], key="geospatial_upload"
    )

    if not uploaded_tif:
        st.session_state.pop("geo_results", None)
    if uploaded_tif:
        try:
            with MemoryFile(uploaded_tif.getvalue()) as mem, mem.open() as src:
                if src.count < 3 or src.crs is None:
                    st.error("Choose a georeferenced TIFF with at least three colour bands.")
                    st.stop()

                # Use the notebook settings only for exact matches to the demo files.
                digest = hashlib.sha256(uploaded_tif.getvalue()).hexdigest()
                sample = digest == "90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce"
                sentinel = digest == "f57186fc62574f123bd15359af55e5efa2e654e2146da662aff2320ff8617b92"
                try:
                    defaults = find_rgb_bands(src)
                except ValueError:
                    defaults = [3, 2, 1] if sample else [None] * 3

                if sample:
                    st.caption("Demo preset · Using the notebook’s assumed RGB order of 3, 2, 1.")
                elif None in defaults:
                    st.info("This file has no clear colour labels. Choose the bands below using your source information.")
                else:
                    st.caption(f"RGB detected · {src.width} × {src.height} pixels")

                modes = {
                    "byte": "Standard RGB (0–255)",
                    "reflectance": "Reflectance (0–0.3)",
                    "dn": "Fixed stretch (0–3000)",
                    "linear": "Linear (0–10000)",
                    "percentile": "Adaptive contrast (2–98%)",
                }
                plain_rgb = all(
                    dtype == "uint8" and scale == 1 and offset == 0
                    for dtype, scale, offset in zip(src.dtypes, src.scales, src.offsets)
                )
                default_mode = "dn" if sample or sentinel else ("byte" if plain_rgb else "percentile")
                key = uploaded_tif.file_id
                with st.expander("Advanced settings", expanded=None in defaults):
                    st.caption(f"{src.crs} · Resolution {src.res} · NoData {src.nodata}")
                    cols = st.columns(3)
                    bands = [
                        col.selectbox(
                            label, range(1, src.count + 1),
                            index=value - 1 if value else None,
                            key=f"{key}_{label}",
                        )
                        for col, label, value in zip(cols, ["Red", "Green", "Blue"], defaults)
                    ]
                    mode = st.selectbox(
                        "Image scaling", list(modes), format_func=modes.get,
                        index=list(modes).index(default_mode), key=f"{key}_mode",
                    )
                    zeros = st.checkbox("Exclude all-black pixels", key=f"{key}_zeros")
                    st.caption("Scaling affects the predictions. Check the source settings for new scenes.")
                    for i, (description, colour) in enumerate(zip(src.descriptions, src.colorinterp)):
                        st.caption(f"Band {i+1} · {description or colour.name} · {src.dtypes[i]} · scale {src.scales[i]} · offset {src.offsets[i]}")
        except Exception as error:
            st.error(str(error))
            st.stop()
        if None not in bands and len(set(bands)) != 3:
            st.warning("Choose a different band for each colour.")
        signature = (uploaded_tif.file_id, bands, mode, zeros)
        if signature != st.session_state.get("geo_signature"):
            st.session_state.pop("geo_results", None)
            st.session_state["geo_signature"] = signature

        if st.button(
            "Run Geospatial Analysis", key="run_geo", type="primary",
            disabled=None in bands or len(set(bands)) != 3
        ):

            temp_path = None

            try:

                with st.spinner(
                    "Processing satellite imagery and generating predictions..."
                ):

                    # Save uploaded GeoTIFF temporarily

                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".tif"
                    ) as temp_file:

                        temp_file.write(uploaded_tif.getvalue())

                        temp_path = temp_file.name

                    # ------------------------------------------------
                    # ORIGINAL RGB PREVIEW
                    # ------------------------------------------------

                    def save_preview(rgb):
                        st.session_state["geo_original_image"] = rgb

                    class_map, confidence_map, area_summary, metadata, profile = (
                        analyze_geotiff(
                            temp_path,
                            model,
                            bands=bands,
                            mode=mode,
                            preview=save_preview,
                            mask_zeros=zeros,
                        )
                    )

                    # ------------------------------------------------
                    # EXPORT RESULTS
                    # ------------------------------------------------

                    workspace = tempfile.TemporaryDirectory()

                    output_files = export_results(
                        class_map,
                        confidence_map,
                        area_summary,
                        metadata,
                        profile,
                        output_dir=workspace.name,
                    )

                    st.session_state["geo_results"] = {
                        "area_summary": area_summary,
                        "metadata": metadata,
                        "output_files": output_files,
                        "source_name": uploaded_tif.name,
                        "workspace": workspace,
                    }

                st.success("Geospatial analysis completed!")

            except Exception as e:

                st.error(f"Analysis failed: {str(e)}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    # ========================================================
    # DISPLAY GEOSPATIAL RESULTS
    # ========================================================

    if "geo_results" in st.session_state:

        results = st.session_state["geo_results"]

        metadata = results["metadata"]
        area_summary = results["area_summary"]
        output_files = results["output_files"]

        st.divider()

        st.subheader("Analysis Overview")
        st.caption(
            f"Area estimate · {metadata['area_basis']} · Mean score weighted by valid pixels"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Area", f"{sum(x['Area_km2'] for x in area_summary):.2f} km²")

        col2.metric("Patches Analysed", metadata["patch_count"])

        col3.metric("Mean Confidence", f"{metadata['mean_confidence'] * 100:.2f}%")

        col4.metric("Low Confidence", f"{metadata['low_confidence_percentage']:.2f}%")

        st.caption(
            f"Source: {results['source_name']} | "
            f"Dimensions: {metadata['width']} × {metadata['height']} | "
            f"CRS: {metadata['crs']}"
        )

        # ----------------------------------------------------
        # ORIGINAL IMAGE AND CLASSIFICATION MAP
        # ----------------------------------------------------

        st.divider()

        st.subheader("Land-Cover Classification Map")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**RGB input after scaling**")

            if "geo_original_image" in st.session_state:

                st.image(
                    st.session_state["geo_original_image"],
                    caption="Satellite image",
                    width="stretch",
                )

        with col2:

            st.markdown("**TerraVision Classification**")

            st.image(
                output_files["landcover_map"],
                caption="Predicted Land-Cover Map",
                width="stretch",
            )

        st.caption(
            "Each 64 × 64 patch receives one predicted land-cover "
            "class. This is patch-based classification, not "
            "pixel-level semantic segmentation."
        )

        # ----------------------------------------------------
        # AREA ANALYTICS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Land-Cover Area Analytics")

        df = pd.DataFrame(area_summary)

        df["Class"] = pd.Categorical(df["Class"], categories=class_names, ordered=True)

        df = df.sort_values("Class").copy()

        percentage_total = df["Percentage"].sum()

        st.caption(
            f"Class distribution accounts for "
            f"{percentage_total:.2f}% of valid pixels."
        )

        st.markdown(
            " ".join(
                f'<span style="color:{CLASS_COLORS_HEX[name]}">■</span> {name} &nbsp;'
                for name in class_names
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "Black marks excluded pixels. Estimated areas include all valid patches, including low-confidence ones."
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                df.sort_values("Area_km2", ascending=True),
                x="Area_km2",
                y="Class",
                orientation="h",
                title="Area by Land-Cover Class",
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX,
                category_orders={"Class": class_names},
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=450,
                showlegend=False,
                xaxis_title="Area (km²)",
                yaxis_title="",
            )

            st.plotly_chart(fig, width="stretch")

        with col2:

            fig = px.pie(
                df,
                names="Class",
                values="Area_km2",
                title="Land-Cover Composition",
                hole=0.48,
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX,
                category_orders={"Class": class_names},
            )

            fig.update_traces(textposition="inside", textinfo="percent+label")

            fig.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=450
            )

            st.plotly_chart(fig, width="stretch")

        st.dataframe(
            df.style.format(
                {"Area_ha": "{:.2f}", "Area_km2": "{:.4f}", "Percentage": "{:.2f}%"}
            ),
            width="stretch",
            hide_index=True,
        )

        # ----------------------------------------------------
        # PREDICTION RELIABILITY
        # ----------------------------------------------------

        st.divider()

        st.subheader("Prediction Reliability")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Model Confidence Map**")

            st.image(output_files["confidence_map"], width="stretch")

            st.caption("Brighter regions indicate higher model confidence.")

        with col2:

            st.markdown("**Low-Confidence Regions**")

            st.image(output_files["low_confidence_map"], width="stretch")

            st.caption("Red regions indicate predictions below 60% confidence.")

        st.warning(
            "Confidence measures the model's certainty, not verified "
            "classification accuracy. Validate predictions before "
            "using area estimates as authoritative measurements."
        )

        # ----------------------------------------------------
        # DOWNLOAD RESULTS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Download Analysis Results")

        download_items = [
            ("Classification GeoTIFF", "geotiff"),
            ("Confidence GeoTIFF", "scores"),
            ("Settings", "settings"),
            ("Land-Cover Map", "landcover_map"),
            ("Confidence Map", "confidence_map"),
            ("Low-Confidence Map", "low_confidence_map"),
            ("Area Summary CSV", "area_summary"),
            ("Patch Predictions CSV", "patch_predictions"),
        ]

        cols = st.columns(3)

        for i, (label, key) in enumerate(download_items):

            file_path = output_files[key]

            if os.path.exists(file_path):

                with open(file_path, "rb") as file:
                    file_bytes = file.read()

                with cols[i % 3]:

                    st.download_button(
                        label=f"Download {label}",
                        data=file_bytes,
                        file_name=os.path.basename(file_path),
                        mime=(
                            "image/png"
                            if file_path.endswith(".png")
                            else (
                                "text/csv"
                                if file_path.endswith(".csv")
                                else (
                                    "application/json"
                                    if file_path.endswith(".json")
                                    else "image/tiff"
                                )
                            )
                        ),
                        key=f"download_{key}",
                    )


# ============================================================
# LAND COVER CATEGORIES
# ============================================================

elif page == "Land Cover":

    st.title("Land Cover Categories")

    st.caption("The ten categories recognized by TerraVision.")

    descriptions = {
        "AnnualCrop": "Agricultural areas with seasonal crops.",
        "Forest": "Regions covered with trees.",
        "HerbaceousVegetation": "Grasslands and low vegetation.",
        "Highway": "Roads and transportation networks.",
        "Industrial": "Factories and industrial regions.",
        "Pasture": "Grasslands used for grazing.",
        "PermanentCrop": "Agricultural areas with long-term crops.",
        "Residential": "Housing and settlement areas.",
        "River": "Natural flowing water bodies.",
        "SeaLake": "Seas and lakes.",
    }

    for i in range(0, len(class_names), 2):

        col1, col2 = st.columns(2)

        for col, name in zip([col1, col2], class_names[i : i + 2]):

            with col:

                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-value"
                         style="font-size:21px;">
                        {name}
                    </div>
                    <div class="metric-label">
                        {descriptions[name]}
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                st.write("")


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Performance":

    st.title("Model Performance")

    st.caption(
        "Evaluation of TerraVision ResNet50 on the original "
        "2,700-image EuroSAT test dataset."
    )

    results_dir = "evaluation/results"

    metrics_path = os.path.join(results_dir, "metrics.json")

    report_path = os.path.join(results_dir, "classification_report.csv")

    matrix_path = os.path.join(results_dir, "confusion_matrix.png")

    predictions_path = os.path.join(results_dir, "evaluation_results.csv")

    required_files = [metrics_path, report_path, matrix_path, predictions_path]

    if not all(os.path.exists(f) for f in required_files):

        st.warning(
            "Evaluation files are missing. " "Run evaluation/evaluate_model.py first."
        )

    else:

        # ----------------------------------------------------
        # LOAD EVALUATION RESULTS
        # ----------------------------------------------------

        with open(metrics_path, "r") as file:
            metrics = json.load(file)

        report_df = pd.read_csv(report_path, index_col=0)

        predictions_df = pd.read_csv(predictions_path)

        # ----------------------------------------------------
        # MAIN METRICS
        # ----------------------------------------------------

        st.subheader("Overall Test Performance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")

        col2.metric("Macro Precision", f"{metrics['macro_precision'] * 100:.2f}%")

        col3.metric("Macro Recall", f"{metrics['macro_recall'] * 100:.2f}%")

        col4.metric("Macro F1-Score", f"{metrics['macro_f1_score'] * 100:.2f}%")

        st.caption(
            f"Test dataset: {metrics['test_images']:,} images | "
            "10 land-cover classes | ResNet50"
        )

        st.divider()

        # ----------------------------------------------------
        # CLASS-WISE PERFORMANCE
        # ----------------------------------------------------

        st.subheader("Class-wise Performance")

        available_classes = [name for name in class_names if name in report_df.index]

        per_class = (
            report_df.loc[available_classes]
            .reset_index()
            .rename(columns={"index": "Class"})
        )

        fig = px.bar(
            per_class,
            x="Class",
            y=["precision", "recall", "f1-score"],
            barmode="group",
            title="Precision, Recall and F1-Score by Class",
            labels={"value": "Score", "variable": "Metric"},
            color_discrete_sequence=["#36d6b0", "#38a6c8", "#8b9cf5"],
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_range=[0, 1.05],
            xaxis_tickangle=-35,
        )

        st.plotly_chart(fig, width="stretch")

        display_report = per_class.copy()

        for column in ["precision", "recall", "f1-score"]:

            display_report[column] = (display_report[column] * 100).round(2)

        st.dataframe(display_report, width="stretch", hide_index=True)

        st.divider()

        # ----------------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------------

        st.subheader("Confusion Matrix")

        st.image(
            matrix_path, caption="Actual Classes vs Predicted Classes", width="stretch"
        )

        st.caption(
            "Diagonal cells represent correct predictions. "
            "Off-diagonal cells represent misclassifications."
        )

        st.divider()

        # ----------------------------------------------------
        # PREDICTION ANALYSIS
        # ----------------------------------------------------

        st.subheader("Prediction Analysis")

        correct = int(predictions_df["Correct"].sum())

        incorrect = len(predictions_df) - correct

        col1, col2 = st.columns(2)

        col1.metric("Correct Predictions", correct)

        col2.metric("Incorrect Predictions", incorrect)

        error_df = predictions_df[predictions_df["Correct"] == False]

        with st.expander("View misclassified images"):

            st.write(f"Total misclassified images: {len(error_df)}")

            st.dataframe(error_df, width="stretch", hide_index=True)

        st.divider()

        # ----------------------------------------------------
        # DOWNLOAD REPORTS
        # ----------------------------------------------------

        st.subheader("Download Evaluation Reports")

        with open(report_path, "rb") as file:
            report_bytes = file.read()

        with open(predictions_path, "rb") as file:
            prediction_bytes = file.read()

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download Classification Report",
                data=report_bytes,
                file_name="terravision_classification_report.csv",
                mime="text/csv",
            )

        with col2:

            st.download_button(
                "Download Test Predictions",
                data=prediction_bytes,
                file_name="terravision_test_predictions.csv",
                mime="text/csv",
            )

        st.success("Evaluation results loaded successfully.")

        st.caption(
            "Results are calculated from the held-out EuroSAT "
            "test set. They are not training accuracy."
        )


# ============================================================
# ABOUT
# ============================================================

elif page == "About":

    st.title("About TerraVision")

    st.write("""
    TerraVision is a satellite image classification application
    powered by deep learning.

    It uses transfer learning with a pretrained ResNet50 model
    to identify ten different land-cover categories.

    **Dataset:** EuroSAT RGB

    **Architecture:** ResNet50

    **Framework:** TensorFlow and Keras

    **Capabilities:**

    - Single satellite image classification
    - Batch image classification
    - GeoTIFF patch-based land-cover analysis
    - Land-cover area estimation
    - Prediction confidence visualization
    """)

    st.caption("TerraVision | Satellite Image Intelligence")
