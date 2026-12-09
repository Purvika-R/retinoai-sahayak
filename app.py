import streamlit as st
from PIL import Image

from core.model import LABELS, load_model, predict

st.set_page_config(page_title="RetinoAI Sahayak", layout="centered")
st.title("RetinoAI Sahayak")
st.caption("Prototype: screens retinal images for diabetic retinopathy (DR).")
st.warning(
    "Research prototype only. Not a medical device. "
    "Every result must be reviewed by an eye specialist."
)


@st.cache_resource
def get_model():
    return load_model()


model = get_model()
if model is None:
    st.error("No trained model found. Check that models\\dr_model.weights.h5 exists.")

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

            if result["grade"] >= 1:
                st.error(
                    f"Refer to an eye specialist. Model prediction: "
                    f"{result['label']} (grade {result['grade']})."
                )
            else:
                st.success(
                    "No DR predicted. This is a screening result, not a diagnosis. "
                    "See a doctor if you have symptoms."
                )

            st.write(f"Model confidence: {result['confidence']:.0%}")
            st.markdown("**Probability by grade**")
            for label in LABELS:
                p = result["probabilities"][label]
                st.write(f"{label}: {p:.1%}")
                st.progress(p)