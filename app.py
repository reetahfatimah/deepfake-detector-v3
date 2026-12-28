import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Deepfake Detector", page_icon="🔍")

st.title("🔍 Deepfake Detector")
st.write("Upload a **face image** — the model will tell you if it's **Real** or **Fake**.")
st.caption("Model: CNN + CBAM Attention — 87.10% accuracy")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cbam_model.keras", safe_mode=False)


model = load_model()

uploaded_file = st.file_uploader("Choose a face image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", width=250)

    img_resized = img.resize((64, 64))
    arr = np.array(img_resized) / 255.0
    arr = np.expand_dims(arr, axis=0)

    with st.spinner("Analyzing..."):
        pred = model.predict(arr, verbose=0)[0][0]

    label = "FAKE" if pred > 0.5 else "REAL"
    confidence = pred if pred > 0.5 else 1 - pred

    if label == "FAKE":
        st.error(f"⚠️ Prediction: **FAKE** (confidence: {confidence*100:.2f}%)")
    else:
        st.success(f"✅ Prediction: **REAL** (confidence: {confidence*100:.2f}%)")

    st.write(f"Raw model output (fake probability): `{pred:.4f}`")