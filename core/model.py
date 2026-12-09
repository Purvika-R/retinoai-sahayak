"""EfficientNetB0 model that grades retinal images on the ICDR scale (0-4)."""
import os

import numpy as np
from PIL import Image, ImageFilter

IMG_SIZE = 224
LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "models", "dr_model.weights.h5")


def build_model(weights="imagenet"):
    """Same architecture as the Colab notebook. EfficientNet takes raw 0-255 input."""
    import tensorflow as tf

    base = tf.keras.applications.EfficientNetB0(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=weights)
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(LABELS), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def load_model(path=MODEL_PATH):
    """Returns the trained model, or None if the weights file is missing."""
    if not os.path.exists(path):
        return None
    model = build_model(weights=None)
    model.load_weights(path)
    return model


def preprocess(image):
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)


def enhance_fundus(image):
    """Same filter the dataset used and the Colab notebook applied."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32)
    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=IMG_SIZE / 30)), dtype=np.float32)
    out = 4 * arr - 4 * blurred + 128

    yy, xx = np.ogrid[:IMG_SIZE, :IMG_SIZE]
    center = (IMG_SIZE - 1) / 2
    inside = (xx - center) ** 2 + (yy - center) ** 2 <= (IMG_SIZE * 0.45) ** 2
    out = np.where(inside[..., None], out, 128)

    return np.expand_dims(np.clip(out, 0, 255).astype(np.float32), axis=0)


def predict(model, image, enhance=True):
    x = enhance_fundus(image) if enhance else preprocess(image)
    probs = np.asarray(model.predict(x, verbose=0))[0]
    idx = int(np.argmax(probs))
    return {
        "grade": idx,
        "label": LABELS[idx],
        "confidence": float(probs[idx]),
        "probabilities": {LABELS[i]: float(p) for i, p in enumerate(probs)},
    }