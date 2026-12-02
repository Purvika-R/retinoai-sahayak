import numpy as np
import tensorflow as tf

from core.model import IMG_SIZE, LABELS, load_model

model = load_model()
val_ds = tf.keras.utils.image_dataset_from_directory(
    "data/train", image_size=(IMG_SIZE, IMG_SIZE), batch_size=32,
        validation_split=0.2, subset="validation", seed=42, shuffle=True)

y_true, y_pred = [], []
for x, y in val_ds:
    y_pred += np.argmax(model.predict(x, verbose=0), axis=1).tolist()
    y_true += y.numpy().tolist()

for i, name in enumerate(LABELS):
    idx = [j for j, t in enumerate(y_true) if t == i]
    correct = sum(y_pred[j] == i for j in idx)
    print(f"{name}: {correct}/{len(idx)} correct")