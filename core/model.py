"""MobileNetV2 transfer-learning model that grades retinal images on the ICDR scale (0-4)."""
import os

import numpy as np
from PIL import Image

IMG_SIZE = 224
LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "models", "dr_model.keras")


def build_model(weights="imagenet"):
    import tensorflow as tf

    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=weights)
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # scale 0-255 to -1..1
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(LABELS), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def load_model(path=MODEL_PATH):
    """Returns the trained model, or None if it has not been trained yet."""
    if not os.path.exists(path):
        return None
    import tensorflow as tf
    return tf.keras.models.load_model(path)


def preprocess(image):
    """PIL image -> array of shape (1, 224, 224, 3) with raw 0-255 values."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)


def predict(model, image):
    probs = np.asarray(model.predict(preprocess(image), verbose=0))[0]
    idx = int(np.argmax(probs))
    return {
        "grade": idx,
        "label": LABELS[idx],
        "confidence": float(probs[idx]),
        "probabilities": {LABELS[i]: float(p) for i, p in enumerate(probs)},
    }
