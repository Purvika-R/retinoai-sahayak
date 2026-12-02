import os

from .model import IMG_SIZE, MODEL_PATH, build_model


def class_weights(data_dir, num_classes=5):
    """Weights inversely proportional to each grade's image count, so rare grades count more."""
    counts = []
    for i in range(num_classes):
        folder = os.path.join(data_dir, str(i))
        files = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
        counts.append(max(len(files), 1))
    total = sum(counts)
    weights = {i: total / (num_classes * c) for i, c in enumerate(counts)}
    return weights, counts


def train(data_dir, epochs=10, fine_tune_epochs=5, batch_size=32, model_path=MODEL_PATH):
    import tensorflow as tf

    common = dict(image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size,
                  validation_split=0.2, seed=42)
    train_ds = tf.keras.utils.image_dataset_from_directory(data_dir, subset="training", **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(data_dir, subset="validation", **common)

    if train_ds.class_names != [str(i) for i in range(5)]:
        raise ValueError(f"Expected folders 0, 1, 2, 3, 4 inside {data_dir}, "
                         f"found: {train_ds.class_names}")

    weights, counts = class_weights(data_dir)
    print(f"Images per grade: {counts}")

    model = build_model()

    # Stage 1: train only the new top layers (backbone frozen)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=weights)

    # Stage 2: unfreeze the last 30 backbone layers and fine-tune with a small learning rate
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                        class_weight=weights)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    return history