"""Streamlit web interface for the ABYSSAL Convolutional Autoencoder prototype.

Allows users to upload a bathymetric image patch and compare the original
128x128 patch with its autoencoder reconstruction when a trained model exists.
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from preprocess import preprocess_pil_image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "abyssal_autoencoder.keras"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


@st.cache_resource
def load_trained_model(model_path_str: str, model_mtime: float) -> tf.keras.Model:
    """Load and cache the Keras autoencoder from disk."""
    return tf.keras.models.load_model(model_path_str)


def load_model_metadata() -> dict:
    """Read optional training metadata JSON."""
    if not METADATA_PATH.exists():
        return {}
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def main() -> None:
    st.set_page_config(page_title="ABYSSAL", layout="centered")

    st.title("ABYSSAL")
    st.subheader("Convolutional Autoencoder for Bathymetric Image Reconstruction.")

    st.info(
        "Demonstrative Prototype: Trained on 12 unlabelled GEBCO 2026 bathymetric "
        "patches for unsupervised image reconstruction. Results are demonstrative only, "
        "not scientifically validated. This tool does not detect volcanoes, classify "
        "seafloor geology, or predict eruptions."
    )

    model_exists = MODEL_PATH.exists()
    metadata = load_model_metadata()

    if not model_exists:
        st.warning(
            "No trained autoencoder was found at `models/abyssal_autoencoder.keras`. "
            "You can preview an uploaded image below, or run `python train.py` first "
            "to train and save the model."
        )
    elif metadata:
        orig_n = metadata.get("original_train_patches")
        val_n = metadata.get("val_patches")
        if orig_n is not None and val_n is not None:
            st.caption(
                f"Loaded autoencoder trained on {orig_n} unlabelled patches "
                f"(validated on {val_n} patches)."
            )

    uploaded_file = st.file_uploader(
        "Upload a bathymetric image patch",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    )

    if uploaded_file is None:
        return

    try:
        image = Image.open(uploaded_file)
        image.load()
    except Exception as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    if not model_exists:
        st.image(image, caption="Uploaded Bathymetric Patch")
        return

    # Preprocess identically to training: RGB -> 128x128 -> float32 in [0.0, 1.0].
    try:
        orig_array = preprocess_pil_image(image)
    except Exception as exc:
        st.error(f"Could not preprocess the uploaded image: {exc}")
        return
    batch_input = np.expand_dims(orig_array, axis=0)

    model = load_trained_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    recon_array = model.predict(batch_input, verbose=0)[0]

    mse = float(np.mean((orig_array - recon_array) ** 2))
    mae = float(np.mean(np.abs(orig_array - recon_array)))

    orig_uint8 = (np.clip(orig_array, 0.0, 1.0) * 255.0).astype(np.uint8)
    recon_uint8 = (np.clip(recon_array, 0.0, 1.0) * 255.0).astype(np.uint8)

    col1, col2 = st.columns(2)
    with col1:
        st.image(orig_uint8, caption="Original Patch (128x128)")
    with col2:
        st.image(recon_uint8, caption="Reconstructed Patch (128x128)")

    st.markdown("### Reconstruction Error")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Mean Squared Error (MSE)", f"{mse:.6f}")
    metric_col2.metric("Mean Absolute Error (MAE)", f"{mae:.6f}")


if __name__ == "__main__":
    main()
