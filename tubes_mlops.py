# =============================================
# STREAMLIT APP - Bird Species Classifier
# Modern UI + Confidence Visualization
# =============================================

import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
import matplotlib.pyplot as plt

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Bird Species Classifier",
    page_icon="🦜",
    layout="centered"
)

# -------------------------------
# LOAD MODEL & LABELS (CACHED)
# -------------------------------
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model("bird_species_model_final.keras")
    except (FileNotFoundError, OSError):
        st.warning("⚠️ Model file not found. Using demo mode.")
        return None

@st.cache_data
def load_labels():
    try:
        with open("class_indices.json") as f:
            labels = json.load(f)
        return {v: k.replace('_', ' ').title() for k, v in labels.items()}
    except FileNotFoundError:
        return {
            0: "Amazon Green Parrot",
            1: "Gray Parrot", 
            2: "Macaw",
            3: "White Parrot"
        }

model = load_model()
class_names = load_labels()
DEMO_MODE = model is None

IMG_SIZE = 224

# -------------------------------
# HEADER
# -------------------------------
st.markdown("""
<h1 style='text-align: center;'>🦜 Bird Species Classifier</h1>
<p style='text-align: center; color: gray;'>Deep Learning · MobileNetV2 · TensorFlow</p>
<hr>
""", unsafe_allow_html=True)

# -------------------------------
# IMAGE UPLOAD
# -------------------------------
st.subheader("📤 Upload Bird Image")
uploaded_file = st.file_uploader(
    "Upload an image (jpg / png)",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------
# PREDICTION
# -------------------------------
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_resized = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with st.spinner("🔍 Analyzing image..."):
        if DEMO_MODE:
            preds = np.random.dirichlet(np.ones(len(class_names)))
        else:
            preds = model.predict(img_array)[0]

    top_idx = np.argmax(preds)
    confidence = preds[top_idx] * 100

    if DEMO_MODE:
        st.info("📌 **DEMO MODE**: This is a random prediction. Train the model to get real predictions.")

    # -------------------------------
    # MAIN RESULT
    # -------------------------------
    st.markdown(f"""
    <h2 style='text-align: center;'>✅ Prediction Result</h2>
    <h3 style='text-align: center; color: green;'>
        {class_names[top_idx]}
    </h3>
    <p style='text-align: center;'>Confidence: <b>{confidence:.2f}%</b></p>
    """, unsafe_allow_html=True)

    # -------------------------------
    # CONFIDENCE BAR CHART
    # -------------------------------
    st.subheader("📊 Prediction Confidence")

    sorted_idx = np.argsort(preds)[::-1]
    labels = [class_names[i] for i in sorted_idx]
    values = preds[sorted_idx] * 100

    fig, ax = plt.subplots()
    ax.barh(labels, values)
    ax.invert_yaxis()
    ax.set_xlabel("Confidence (%)")
    st.pyplot(fig)

# -------------------------------
# SIDEBAR INFO
# -------------------------------
st.sidebar.title("ℹ️ About")
st.sidebar.markdown(
    """
    **Bird Species Classifier**

    - CNN with **MobileNetV2**
    - Transfer Learning (ImageNet)
    - Trained on custom Kaggle dataset

    Classes:
    - Amazon Green Parrot
    - Gray Parrot
    - Macaw
    - White Parrot
    """
)

st.sidebar.markdown("---")
st.sidebar.markdown("👨‍💻 Developed with TensorFlow & Streamlit")