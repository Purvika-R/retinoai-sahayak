# RetinoAI Sahayak

A prototype that takes a retinal fundus image and predicts the diabetic retinopathy (DR) level on the ICDR scale:

| Grade | Label |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

Built with Python, TensorFlow (MobileNetV2 transfer learning), and Streamlit. This is a research prototype, not a medical device.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10 to 3.12 is recommended for TensorFlow.

## Train

1. Download the APTOS 2019 Blindness Detection dataset from Kaggle.
2. Sort the images into grade folders:

```bash
python prepare_data.py --csv path/to/train.csv --images path/to/train_images --out data/train
```

3. Train the model:

```bash
python train.py --data data/train --epochs 5
```

This saves `models/dr_model.keras`.

## Run the app

```bash
streamlit run app.py
```

Upload a retina image and click **Predict DR level**.

## Tests

```bash
python -m unittest test -v
```

## Structure

```
app.py              Streamlit UI
train.py            Training entry point
prepare_data.py     Sorts APTOS images into grade folders
core/
  model.py          Model, preprocessing, prediction
  train.py          Training loop
models/             Saved model (created by training)
data/               Training images (not committed)
test.py
```

## Limitations

- Uses plain transfer learning with no image enhancement, lesion segmentation, or Grad-CAM yet.
- The APTOS dataset is imbalanced, so accuracy on rare grades may be low.
- Results must be reviewed by a qualified clinician.
