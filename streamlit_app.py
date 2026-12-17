"""
Web app (online deployment) for Facial Emotion Recognition, built with Streamlit.
Deployed for free on Streamlit Community Cloud straight from the GitHub repo.

The prediction itself (face detection + CNN) is in predictor.py - the same code the Gradio app uses.

Run locally:  streamlit run streamlit_app.py     then open http://localhost:8501
"""
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from model import EMOTIONS

st.set_page_config(page_title="Facial Emotion Recognition", page_icon="😄", layout="wide")


@st.cache_resource          # load the model only once, not on every click
def load_predictor():
    import predictor
    return predictor


predictor = load_predictor()
EMOJI = predictor.EMOJI

st.title("😄 Facial Emotion Recognition")
st.markdown(
    "A **CNN trained from scratch on FER2013** (35,887 faces, 7 emotions) - **71% test accuracy**. "
    "Upload a photo, take one with your camera, or try an example - every detected face gets an emotion.")
st.caption("Emotions: " + "   ".join(f"{EMOJI[e]} {e}" for e in EMOTIONS))

tab_upload, tab_camera, tab_examples = st.tabs(["📁 Upload photo", "📷 Camera", "🖼️ Examples"])

image = None
with tab_upload:
    file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png", "webp"])
    if file is not None:
        image = Image.open(file)
with tab_camera:
    # only ask for camera permission when the user turns it on
    shot = st.camera_input("Take a photo") if st.toggle("Turn on camera") else None
    if shot is not None:
        image = Image.open(shot)
with tab_examples:
    examples = sorted((Path(__file__).parent / "examples").glob("*"))
    choice = st.radio("Pick an example", [p.stem for p in examples], horizontal=True, index=None)
    if choice is not None:
        image = Image.open(next(p for p in examples if p.stem == choice))

if image is None:
    st.info("👆 Upload a photo, use the camera, or pick an example to start.")
    st.stop()

result, probs, text = predictor.analyse(np.array(image.convert("RGB")))

col_img, col_probs = st.columns([3, 2])
with col_img:
    st.image(result, caption="Result", width="stretch")
with col_probs:
    st.markdown(text)
    st.subheader("Probabilities (largest face)")
    for emotion, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        st.progress(p, text=f"{EMOJI[emotion]} {emotion} - {p * 100:.1f}%")

with st.expander("ℹ️ How it works"):
    st.markdown(
        "1. **Face detection** - OpenCV Haar cascade finds every face in the photo.\n"
        "2. **Preprocessing** - each face is cropped, converted to grayscale, resized to 48x48, scaled to [-1, 1] "
        "(exactly like the training data).\n"
        "3. **CNN** - 4 blocks of (Conv3x3 -> BatchNorm -> ReLU) x2 -> MaxPool -> Dropout, then Global Average "
        "Pooling -> Fully Connected -> 7 outputs -> Softmax.\n"
        "4. **Test-time augmentation** - the prediction is averaged with the mirrored face.")
