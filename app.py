"""Streamlit demo: upload a brain MRI image and classify it with the fine-tuned EfficientNetB0 model."""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).parent
MODEL_PATHS = [
    BASE_DIR / "brain_tumor_efficientnetb0_finetuned.keras",
    BASE_DIR / "brain_tumor_efficientnetb0_finetuned.h5",
]
SAMPLES_DIR = BASE_DIR / "samples"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No tumor",
    "pituitary": "Pituitary tumor",
}
LOW_CONFIDENCE = 60.0  # below this (%), the prediction is flagged as uncertain

st.set_page_config(page_title="Brain tumor MRI classifier", page_icon=":material/neurology:")


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    import tensorflow as tf  # imported here so the page renders before TensorFlow loads

    for path in MODEL_PATHS:
        if path.exists():
            return tf.keras.models.load_model(path)
    return None


def predict(model, image: Image.Image) -> np.ndarray:
    # Same preprocessing as training: RGB, 224x224, raw 0-255 pixels
    # (EfficientNetB0 rescales internally).
    img = image.convert("RGB").resize(IMG_SIZE, Image.NEAREST)
    batch = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)
    return model.predict(batch, verbose=0)[0]


st.title(":material/neurology: Brain tumor MRI classifier")
st.caption(
    "Upload a brain MRI scan and a fine-tuned EfficientNetB0 model will classify it as "
    "glioma, meningioma, pituitary tumor, or no tumor (89% accuracy on 1,600 test images)."
)

uploaded = st.file_uploader(
    "Upload an MRI image",
    type=["jpg", "jpeg", "png"],
    max_upload_size=10,
    help="Drag and drop a file here, or click to browse. JPG or PNG, up to 10 MB.",
)

samples = sorted(SAMPLES_DIR.glob("*.jpg")) if SAMPLES_DIR.exists() else []
sample_choice = None
if samples and uploaded is None:
    sample_choice = st.segmented_control(
        "Or try a sample image",
        options=[p.stem for p in samples],
        format_func=lambda name: LABELS.get(name, name),
        key="sample",
    )

if uploaded is not None:
    source_name = uploaded.name
    image_file = uploaded
elif sample_choice is not None:
    source_name = f"Sample: {LABELS.get(sample_choice, sample_choice)}"
    image_file = SAMPLES_DIR / f"{sample_choice}.jpg"
else:
    st.info("Upload an MRI image or pick a sample above to get a prediction.", icon=":material/upload:")
    st.stop()

try:
    image = Image.open(image_file)
    image.load()
except Exception:
    st.error("This file could not be read as an image. Please upload a JPG or PNG MRI scan.")
    st.stop()

model = load_model()
if model is None:
    st.error(
        "No trained model found. Run `python Brain_Tumor_Classification.py train` first.",
        title="Model missing",
    )
    st.stop()

probs = predict(model, image)
top = int(np.argmax(probs))
top_class = CLASS_NAMES[top]
confidence = float(probs[top]) * 100

left, right = st.columns(2, gap="large")

with left:
    st.image(image, caption=source_name, alt=f"Uploaded brain MRI scan: {source_name}", width="stretch")

with right:
    with st.container(border=True):
        st.metric("Prediction", LABELS[top_class])
        st.metric("Confidence", f"{confidence:.1f}%")

    st.subheader("Probability per class")
    for i in np.argsort(probs)[::-1]:
        p = float(probs[i])
        st.progress(p, text=f"{LABELS[CLASS_NAMES[i]]}: {p * 100:.1f}%")

if confidence < LOW_CONFIDENCE:
    st.warning(
        "The model is not confident about this image. It may be a different type of scan, "
        "or a condition the model was not trained on.",
        title="Low confidence",
    )

st.caption(
    ":material/info: **Limitations:** the model was trained on a single Kaggle dataset and works best on "
    "plain grayscale MRI slices like the sample images. Images from other sources, especially high-grade "
    "gliomas such as glioblastoma, may be misclassified as no tumor or meningioma. "
    "For educational and research purposes only. Not a medical diagnosis."
)
