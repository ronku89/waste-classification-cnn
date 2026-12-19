import base64
import io
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_pre
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobile_pre


APP_NAME = "Smart Waste Classifier"

DRIVE_DIR = Path("/content/drive/MyDrive/waste_project/models")
MODELS_DIR = DRIVE_DIR if DRIVE_DIR.exists() else Path(__file__).resolve().parent.parent / "models"
IMG_SIZE = (224, 224)


MODELS = {"ResNet50 (best)": ("resnet50.keras", resnet_pre),
          "MobileNetV2 (fast)": ("mobilenetv2.keras", mobile_pre),
          "Custom CNN (baseline)": ("custom_cnn.keras", lambda x: x / 255.0)}

CLASS_NAMES = ["Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
               "Paper", "Plastic", "Textile Trash", "Vegetation"]

ICONS = {"Cardboard": "📦", "Food Organics": "🍎", "Glass": "🍾", "Metal": "🥫",
         "Miscellaneous Trash": "🗑️", "Paper": "📄", "Plastic": "🧴",
         "Textile Trash": "👕", "Vegetation": "🌿"}

st.set_page_config(page_title=APP_NAME, page_icon="♻️", layout="wide")

STYLE = """
<style>
/* Page: plain dark gray background, no header or footer */
[data-testid="stHeader"], footer {display: none;}
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: #26282c !important; overflow: hidden !important;}

/* White rounded card, centered (a little below the middle) */
[data-testid="stMainBlockContainer"], .block-container {
    position: fixed; top: 57%; left: 50%; transform: translate(-50%, -50%);
    width: min(1000px, 94vw); max-width: none; min-height: 0;
    padding: 34px 40px; background: white; border-radius: 28px;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5);}

/* Title: sits ABOVE the card, on the gray background */
[data-testid="stMainBlockContainer"]::before, .block-container::before {
    content: "♻️ APP_NAME_HERE"; position: absolute; top: -105px; left: 0; right: 0;
    text-align: center; font-size: 56px; font-weight: 800; line-height: 1.3;
    background: linear-gradient(90deg, #11998e, #38ef7d);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;}

/* Force dark text and light widgets, so everything is readable on white */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, label {
    color: #222 !important; font-weight: 600;}
[data-baseweb="select"] > div {
    background: #f3f4f6 !important; border: 1px solid #d1d5db !important;}
[data-baseweb="select"] * {color: #111 !important;}
[data-baseweb="select"] svg {fill: #111 !important;}
[data-testid="stFileUploaderDropzone"] {
    background: #f3f4f6 !important; border: 1px dashed #9ca3af !important;}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p {color: #333 !important;}
[data-testid="stFileUploaderDropzone"] button {
    background: white !important; color: #111 !important; border: 1px solid #d1d5db !important;}
[data-testid="stFileUploaderFile"] {background: #e5e7eb !important;}
[data-testid="stFileUploaderFile"] * {color: #111 !important;}

/* Right side: dotted box with the image and the prediction bar */
.box {max-width: 400px; margin: 0 auto; padding: 14px;
      border: 2px dashed #bbb; border-radius: 18px;
      display: flex; flex-direction: column; gap: 14px;}
.photo {width: 100%; height: min(320px, 38vh); object-fit: cover; border-radius: 12px;}
.empty {height: min(320px, 38vh); display: flex; align-items: center;
        justify-content: center; text-align: center; color: gray; font-size: 18px;}
.pred {width: 100%; height: 50px; border-radius: 10px; color: white; font-size: 19px;
       font-weight: 700; display: flex; align-items: center; justify-content: center;
       background: linear-gradient(135deg, #11998e, #38ef7d);}
.wait {background: transparent; border: 1px solid #ccc; color: gray; font-weight: 400;}
</style>
"""
st.markdown(STYLE.replace("APP_NAME_HERE", APP_NAME), unsafe_allow_html=True)


@st.cache_resource
def load_model(file_name):
        return tf.keras.models.load_model(str(MODELS_DIR / file_name), compile=False)


def to_base64(img):
    small = img.copy()
    small.thumbnail((500, 500))
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


left, right = st.columns(2, gap="large", vertical_alignment="center")

with left:
    choice = st.selectbox("Model", list(MODELS))
    file_name, preprocess = MODELS[choice]
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    predict = st.button("Predict", type="primary")

image = Image.open(uploaded).convert("RGB") if uploaded is not None else None

with right:
    bar = '<div class="pred wait">Prediction will appear here</div>'

    if predict and image is None:
        bar = '<div class="pred wait">Please upload an image first</div>'

    elif predict and not (MODELS_DIR / file_name).exists():
        bar = f'<div class="pred wait">Model file not found: {file_name}</div>'

    elif predict:
        with st.spinner("Analysing..."):
            model = load_model(file_name)

            resized = image.resize(IMG_SIZE, Image.NEAREST)
            batch = preprocess(np.expand_dims(np.array(resized, dtype="float32"), axis=0))
            probabilities = model.predict(batch, verbose=0)[0]

        best = int(np.argmax(probabilities))
        confidence = float(probabilities[best]) * 100
        name = CLASS_NAMES[best]
        unsure = " (not sure)" if confidence < 60 else ""
        bar = f'<div class="pred">{ICONS[name]} {name} &nbsp;·&nbsp; {confidence:.1f}%{unsure}</div>'

    if image is not None:
        picture = f'<img class="photo" src="data:image/jpeg;base64,{to_base64(image)}">'
    else:
        picture = '<div class="empty">Upload an image to start</div>'

    st.markdown(f'<div class="box">{picture}{bar}</div>', unsafe_allow_html=True)
