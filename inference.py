"""Shared EuroSAT RGB inference contract."""

from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input

CLASS_NAMES = "AnnualCrop Forest HerbaceousVegetation Highway Industrial Pasture PermanentCrop Residential River SeaLake".split()
ROOT = Path(__file__).resolve().parent


def load_network():
    net = tf.keras.models.load_model(
        ROOT / "models/terravision_resnet50.keras", compile=False
    )
    if net.input_shape[1:] != (224, 224, 3) or net.output_shape[-1] != 10:
        raise ValueError("Expected the 10-class EuroSAT RGB model.")
    net.infer = tf.function(
        lambda x: net(x, training=False),
        input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)],
    )
    return net


def resize(image):
    return tf.image.resize(
        np.asarray(ImageOps.exif_transpose(image).convert("RGB")), (224, 224)
    ).numpy()


def predict(net, batch):
    x = preprocess_input(tf.convert_to_tensor(batch, dtype=tf.float32))
    p = np.asarray(net.infer(x) if hasattr(net, "infer") else net(x, training=False))
    if (
        p.shape != (len(batch), 10)
        or not np.isfinite(p).all()
        or not np.allclose(p.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid EuroSAT predictions")
    return p


def gradcam(net, resized, index):
    """Use the pre-softmax class logit to avoid gradient saturation."""
    features = tf.keras.Model(net.inputs, net.get_layer("conv5_block3_out").output)
    with tf.GradientTape() as tape:
        activations = features(
            preprocess_input(tf.constant(resized[None])), training=False
        )
        tape.watch(activations)
        pooled = tf.reduce_mean(activations, axis=(1, 2))
        score = tf.reduce_sum(pooled * net.layers[-1].kernel[:, index])
    weights = tf.reduce_mean(tape.gradient(score, activations), axis=(1, 2))
    heat = tf.nn.relu(tf.reduce_sum(activations * weights[:, None, None, :], -1))[0]
    return tf.math.divide_no_nan(heat, tf.reduce_max(heat)).numpy()
