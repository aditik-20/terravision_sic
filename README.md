# TerraVision · EuroSAT RGB
Open the extracted TerraVision folder in VS Code. The original ten-output ResNet50 is included. This GitHub package omits the training images and generated scene exports. For local re-evaluation and the file audit, restore EuroSAT_RGB from the full project first. No download or training is required after installing dependencies.

## Run on Windows
Use 64-bit Python 3.12 and a terminal in the extracted project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux or macOS create the environment with python3.12 -m venv .venv and use .venv/bin/python for the next two commands. The verification environment was Linux CPU with Python 3.12 and tensorflow-cpu 2.22.0. The requirements use the standard TensorFlow distribution for portability.

## Demonstration

1. Open Classify and select a JPG from test_images. The warm overlay shows positive Grad-CAM evidence at the last convolutional block. Its native resolution is 7 × 7. Download all ten scores.
2. Open Batch Analysis and choose multiple files or enable folder selection. Confidence in the CSV is on a 0–1 scale. The 60% review threshold is a heuristic. The 32 demo tiles are examples, separate from the evaluation protocol.
3. Open Geospatial Analysis and choose data/geospatial/sentinel2_small.tif. Band descriptions identify red, green and blue as 3, 2 and 1. Choose Raw 0–3000 to reproduce the experimental fixed stretch. The second file, sample.tif, lacks colour labels. Use 3, 2 and 1 only to reproduce the notebook assumption. Leave zero masking unchecked to reproduce these runs. Check product documentation for radiometric offsets, scale and band order before interpreting results.
4. Open Performance to inspect the confusion matrix, class metrics and errors. Only the original EuroSAT test split has reference labels here.

## Verified results

The original VS Code evaluation used Pillow resizing and recorded 2,596 correct predictions. The training notebook used TensorFlow bilinear resizing. All corrected paths use TensorFlow resizing before ResNet50 preprocessing. Rerunning the original weights on the same 2,700 filenames produced 2,599 correct and 101 incorrect predictions. Accuracy was 96.26% and macro F1 was 96.11%. This is a repeat evaluation of the supplied split. The supplied split metadata cannot establish geographic independence.

See evaluation/results for per-image scores, class metrics, calibration bins, confusion matrix, hash audit and model fingerprint. The original project included a dynamic CRS calculation, masked reads and batch CSV downloads. Those capabilities are retained. This revision also checks RGB settings, keeps inference batches bounded, uses symmetric edge padding and fills missing context with the valid tile median. Only valid source pixels receive predictions. The dashboard isolates exports by analysis and clears old results when inputs change.

## Reading the maps

A 64 × 64 tile at 10 m spans 640 × 640 m. One dominant label fills its valid pixels. A Highway tile can contain buildings, vegetation and roads. Its assigned area cannot measure paved area. Confidence is the maximum softmax score. The dashboard averages it over valid pixels. The class raster uses IDs 0–9 in settings.json order with 255 for missing pixels. The score raster uses -1 for missing pixels.

Area uses the affine determinant and projected unit conversion or an approximate average from a geographic footprint. For large geographic extents or strongly distorted projections, first reproject to a suitable local equal-area grid near 10 m. The app reads source bands in memory and caps scenes at 16 million pixels. Crop larger products. Supply cloud and shadow masks as source NoData before analysis. The optional zero mask excludes all-black pixels and may remove real dark regions.

In outputs, percentile stretches each channel between the 2nd and 98th percentiles. Linear divides by 10,000. The dn setting divides by 3,000. All modes clip before RGB conversion. These are sensitivity experiments. No independent scene labels were supplied. The results do not establish which setting is most accurate.

## Independent mapping evaluation

Copy the blank_reference.csv for one scene to a new filename. Independently assign Actual_Class using matching-date reference data and the exact EuroSAT names in settings.json. Use the dominant class within each labelled footprint. Leave uncertain or incompatible rows empty and document exclusions. Select locations independently of predictions. Use separate locations for method selection and final validation. Run the following from the project environment.

```bash
python evaluation/validate_patches.py outputs/sample my_reference.csv
```

The report measures labelled patch agreement. Pixel-level area errors would require aligned, compatible reference coverage. Do not use predictions as ground truth.

## Reproduce from the project root

```bash
python test_model.py
python test_dashboard.py
python test_geospatial.py
python evaluation/evaluate_model.py
python evaluation/audit.py
```

The geospatial test regenerates both scene folders. Preserve edited labels outside those folders. The evaluation script reads the fixed filename manifest from evaluation/test_split.csv and regenerates the dashboard metrics. The original model stays unchanged.

## Optional notebooks

The first notebook is a fresh Colab training workflow with the original frozen ResNet50 head and optional validation-selected fine-tuning disabled by default. It saves new runs separately. The second imports the dashboard pipeline for mapping and sensitivity comparisons. Keep the extracted project directory together. Both notebooks were syntax checked. New training and Colab execution were outside the verification run.
