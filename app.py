import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras import layers, models

st.set_page_config(page_title="Deepfake Detector", page_icon="🔍")

st.title("🔍 Deepfake Detector")
st.write("Upload a **face image** — the model will tell you if it's **Real** or **Fake**.")
st.caption("Model: CNN + CBAM Attention — 87.10% accuracy")


def cbam_block(x, ratio=16):
    c = x.shape[-1]
    a = layers.GlobalAveragePooling2D()(x)
    b = layers.GlobalMaxPooling2D()(x)
    d1 = layers.Dense(max(c // ratio, 1), activation='relu')
    d2 = layers.Dense(c)
    ch = layers.Activation('sigmoid')(layers.Add()([d2(d1(a)), d2(d1(b))]))
    x = layers.multiply([x, layers.Reshape((1, 1, c))(ch)])

    avg = layers.Lambda(lambda t: tf.reduce_mean(t, -1, keepdims=True))(x)
    mx  = layers.Lambda(lambda t: tf.reduce_max(t, -1, keepdims=True))(x)
    sp = layers.Conv2D(1, 7, padding='same', activation='sigmoid')(
        layers.Concatenate()([avg, mx]))
    return layers.multiply([x, sp])


def build_cbam_model(input_shape=(64, 64, 3)):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D()(layers.BatchNormalization()(x))

    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(layers.BatchNormalization()(x))

    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(layers.BatchNormalization()(x))

    x = cbam_block(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    return models.Model(inputs, outputs, name="CBAM")


@st.cache_resource
def load_model():
    model = build_cbam_model()
    model.load_weights("cbam_weights_final.weights.h5")
    return model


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
