import numpy as np
import pandas as pd

from io import BytesIO
from PIL import Image, ImageOps
from inference import CLASS_NAMES, resize, predict


def prepare_image(uploaded_file):
    """Prepare one uploaded satellite image for ResNet50."""

    image_bytes = uploaded_file.getvalue()

    with Image.open(BytesIO(image_bytes)) as image:
        return resize(image)


def process_image_batch(uploaded_files, model, batch_size=32):
    """
    Classify multiple uploaded satellite images.

    Returns:
        predictions_df: image-level prediction report
        skipped_files: files that could not be processed
    """

    results = []
    skipped_files = []

    image_batch = []
    file_batch = []

    def predict_current_batch():

        if not image_batch:
            return

        batch = np.asarray(image_batch, dtype=np.float32)
        probabilities = predict(model, batch)

        for filename, probs in zip(file_batch, probabilities):

            sorted_indices = np.argsort(probs)[::-1]

            predicted_index = int(sorted_indices[0])

            results.append(
                {
                    "Image": filename,
                    "Low_Confidence": bool(probs[predicted_index] < 0.60),
                    "Predicted_Class": CLASS_NAMES[predicted_index],
                    "Confidence": float(probs[predicted_index]),
                    "Top_2_Class": CLASS_NAMES[int(sorted_indices[1])],
                    "Top_2_Confidence": float(probs[sorted_indices[1]]),
                    "Top_3_Class": CLASS_NAMES[int(sorted_indices[2])],
                    "Top_3_Confidence": float(probs[sorted_indices[2]]),
                }
            )

        image_batch.clear()
        file_batch.clear()

    for uploaded_file in uploaded_files:

        try:
            image = prepare_image(uploaded_file)

            image_batch.append(image)
            file_batch.append(uploaded_file.name)

        except Exception as error:
            skipped_files.append({"Image": uploaded_file.name, "Reason": str(error)})

        if len(image_batch) >= batch_size:
            predict_current_batch()
    # Process remaining images
    predict_current_batch()

    predictions_df = pd.DataFrame(results)

    return predictions_df, skipped_files
