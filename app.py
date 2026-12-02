import streamlit as st
from PIL import Image

from core.model import LABELS, load_model, predict

CONFIDENCE_THRESHOLD = 0.60

st.set_page_config(page_title="RetinoAI Sahayak", layout="centered")
st.title("RetinoAI Sahayak")
st.caption("Prototype: predicts diabetic retinopathy severity from a retinal image.")
st.warning("Research prototype only. Not a medical device. A qualified doctor must review every result.")


@st.cache_resource
def get_model():
    return load_model()


model = get_model()
if model is None:
    st.error("No trained model found. Run `python train.py --data data/train` first.")

uploaded = st.file_uploader("Upload a retinal fundus image", type=["png", "jpg", "jpeg"])

if uploaded:
    try:
        image = Image.open(uploaded)
        image.load()
    except Exception:
        st.error("This file could not be read as an image. Please upload a PNG or JPG.")
    else:
        st.image(image, caption="Uploaded image")
        if st.button("Predict DR level", type="primary", disabled=model is None):
            with st.spinner("Analysing image..."):
                result = predict(model, image)

            if result["confidence"] < CONFIDENCE_THRESHOLD:
                st.warning(
                    f"Inconclusive: the model is only {result['confidence']:.0%} sure. "
                    "Try a clearer image, or have a doctor review it."
                )
            else:
                st.subheader(f"Prediction: {result['label']} (grade {result['grade']})")
                st.write(f"Confidence: {result['confidence']:.0%}")

            st.markdown("**Probability by grade**")
            for label in LABELS:
                p = result["probabilities"][label]
                st.write(f"{label}: {p:.1%}")
                st.progress(p)