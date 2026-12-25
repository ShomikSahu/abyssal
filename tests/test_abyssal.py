"""Automated verification suite for the ABYSSAL bathymetric autoencoder prototype."""

import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import app as abyssal_app
from evaluate import _format_patch_title
from model import build_autoencoder_model
from prepare_dataset import (
    METADATA_COLUMNS,
    compute_patch_hash,
    load_geotiff,
    render_bathymetry_patch,
)
from preprocess import (
    IMAGE_SIZE,
    augment_training_patches,
    load_unlabelled_dataset,
    preprocess_pil_image,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
UNLABELLED_DIR = DATASET_DIR / "unlabelled"
METADATA_CSV = DATASET_DIR / "metadata.csv"
RAW_GEOTIFF = ROOT_DIR / "raw_data" / "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff.tif"
SAVED_MODEL_PATH = ROOT_DIR / "models" / "abyssal_autoencoder.keras"
MODEL_METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"


# ---------------------------------------------------------------------------
# 1. Dataset & Metadata Validation
# ---------------------------------------------------------------------------


def test_metadata_csv_and_patches_consistency():
    assert METADATA_CSV.exists(), "dataset/metadata.csv is missing"
    with METADATA_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == METADATA_COLUMNS
        rows = list(reader)

    assert len(rows) == 12
    png_names = sorted(p.name for p in UNLABELLED_DIR.glob("*.png"))
    meta_names = sorted(r["image_filename"] for r in rows)
    assert png_names == meta_names

    for row in rows:
        patch_file = UNLABELLED_DIR / row["image_filename"]
        assert patch_file.exists()
        with Image.open(patch_file) as img:
            assert img.size == IMAGE_SIZE
            assert img.mode == "RGB"

        min_lon, center_lon, max_lon = (
            float(row["min_lon"]),
            float(row["center_lon"]),
            float(row["max_lon"]),
        )
        min_lat, center_lat, max_lat = (
            float(row["min_lat"]),
            float(row["center_lat"]),
            float(row["max_lat"]),
        )
        min_elev, max_elev = float(row["min_elevation_m"]), float(row["max_elevation_m"])

        assert min_lon < center_lon < max_lon
        assert min_lat < center_lat < max_lat
        assert min_elev <= max_elev
        assert row["patch_dimensions"] == "128x128"
        assert row["assigned_class"] == "unlabelled"
        assert len(row["patch_hash"]) == 16


def test_raw_gebco_geotiff_loads_cleanly():
    assert RAW_GEOTIFF.exists(), "Raw GEBCO GeoTIFF is missing"
    elev, bounds_fn, dlon, dlat, crs_str = load_geotiff(RAW_GEOTIFF)
    assert elev.ndim == 2
    assert elev.shape == (264, 288)
    assert "4326" in crs_str
    assert dlon > 0 and dlat < 0
    min_lon, max_lon, min_lat, max_lat = bounds_fn(0, 128, 0, 128)
    assert min_lon < max_lon and min_lat < max_lat


# ---------------------------------------------------------------------------
# 2. Preprocessing, Split, and Augmentation Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode,size", [("RGB", (128, 128)), ("L", (64, 64)), ("RGBA", (200, 150))])
def test_preprocess_pil_image_shape_dtype_and_range(mode, size):
    rng = np.random.default_rng(0)
    if mode == "L":
        arr = rng.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8)
    elif mode == "RGBA":
        arr = rng.integers(0, 256, size=(size[1], size[0], 4), dtype=np.uint8)
    else:
        arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)

    pil_img = Image.fromarray(arr)
    out = preprocess_pil_image(pil_img)

    assert out.shape == (128, 128, 3)
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_deterministic_split_and_augmentation_isolation():
    X_train_1, X_val_1, train_files_1, val_files_1 = load_unlabelled_dataset(
        UNLABELLED_DIR, test_size=0.25, random_state=42
    )
    X_train_2, X_val_2, train_files_2, val_files_2 = load_unlabelled_dataset(
        UNLABELLED_DIR, test_size=0.25, random_state=42
    )

    assert train_files_1 == train_files_2
    assert val_files_1 == val_files_2
    assert np.array_equal(X_train_1, X_train_2)
    assert np.array_equal(X_val_1, X_val_2)

    assert len(train_files_1) == 9
    assert len(val_files_1) == 3
    assert set(train_files_1).isdisjoint(set(val_files_1))

    # Matches recorded model_metadata.json split
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert train_files_1 == metadata["train_files"]
    assert val_files_1 == metadata["val_files"]

    # Augmentation doubles training patches via horizontal flip and does not mutate input
    X_val_before = X_val_1.copy()
    X_train_aug = augment_training_patches(X_train_1)
    assert X_train_aug.shape == (18, 128, 128, 3)
    assert np.array_equal(X_train_aug[:9], X_train_1)
    assert np.array_equal(X_train_aug[9:], X_train_1[:, :, ::-1, :])
    assert np.array_equal(X_val_1, X_val_before)


# ---------------------------------------------------------------------------
# 3. Model Architecture, Serialization, and Saved-Model Baseline Verification
# ---------------------------------------------------------------------------


def test_model_architecture_and_parameter_count():
    model = build_autoencoder_model(input_shape=(128, 128, 3))
    assert model.input_shape == (None, 128, 128, 3)
    assert model.output_shape == (None, 128, 128, 3)
    assert model.get_layer("enc_pool3").output.shape == (None, 16, 16, 64)

    trainable_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    assert model.count_params() == 84035
    assert trainable_params == 84035
    assert type(model.optimizer).__name__ == "Adam"
    assert model.loss == "mse"


def test_model_serialization_reload_and_inference(tmp_path):
    tf.keras.utils.set_random_seed(42)
    model = build_autoencoder_model()
    sample = np.random.default_rng(42).random((2, 128, 128, 3), dtype=np.float32)
    pred_before = model.predict(sample, verbose=0)

    save_path = tmp_path / "roundtrip_autoencoder.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    pred_after = reloaded.predict(sample, verbose=0)

    assert pred_after.shape == (2, 128, 128, 3)
    assert float(pred_after.min()) >= 0.0 and float(pred_after.max()) <= 1.0
    assert np.allclose(pred_before, pred_after, atol=1e-6)


def test_saved_baseline_model_reproduces_documented_validation_metrics():
    assert SAVED_MODEL_PATH.exists(), "Saved baseline model is missing"
    saved = tf.keras.models.load_model(SAVED_MODEL_PATH)
    assert saved.count_params() == 84035

    _, X_val, _, val_files = load_unlabelled_dataset(
        UNLABELLED_DIR, test_size=0.25, random_state=42
    )
    preds = saved.predict(X_val, verbose=0)
    assert preds.shape == X_val.shape
    assert np.all(np.isfinite(preds))
    assert float(preds.min()) >= 0.0 and float(preds.max()) <= 1.0

    val_mse = float(np.mean((X_val - preds) ** 2))
    val_mae = float(np.mean(np.abs(X_val - preds)))
    assert val_mse == pytest.approx(0.000497, abs=1e-5)
    assert val_mae == pytest.approx(0.014640, abs=1e-5)

    # Deterministic repeat inference
    preds_repeat = saved.predict(X_val, verbose=0)
    assert np.allclose(preds, preds_repeat, atol=1e-7)


# ---------------------------------------------------------------------------
# 4. Evaluation Helpers & Dataset Preparation CLI Validation
# ---------------------------------------------------------------------------


def test_format_patch_title_wraps_patch_suffix_not_west_longitude():
    title_128 = _format_patch_title("gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_r0_c0.png")
    assert title_128 == "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff\n_r0_c0.png"

    title_64 = _format_patch_title("gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_w64_r64_c0.png")
    assert title_64 == "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff\n_w64_r64_c0.png"


def test_render_bathymetry_patch_and_hash():
    synthetic = np.linspace(-4000.0, -500.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    img = render_bathymetry_patch(synthetic, 0.004167, -0.004167, 3.0, -8000.0, 0.0)
    assert img.size == (128, 128)
    assert img.mode == "RGB"

    h1 = compute_patch_hash(synthetic)
    h2 = compute_patch_hash(synthetic.copy())
    h3 = compute_patch_hash(synthetic + 10.0)
    assert h1 == h2 and h1 != h3 and len(h1) == 16


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--window-size", "4"],
        ["--stride", "0"],
        ["--min-elev", "0", "--max-elev", "-1000"],
    ],
)
def test_prepare_dataset_cli_rejects_invalid_arguments(bad_args):
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "prepare_dataset.py"), *bad_args],
        capture_output=True,
        text=True,
        cwd=str(ROOT_DIR),
    )
    assert proc.returncode != 0


# ---------------------------------------------------------------------------
# 5. Streamlit App Verification
# ---------------------------------------------------------------------------


def test_streamlit_app_renders_cleanly_with_model():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("ABYSSAL" in t.value for t in at.title)
    assert len(at.info) >= 1
    assert len(at.warning) == 0


def test_streamlit_app_handles_missing_model_gracefully(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(abyssal_app, "MODEL_PATH", tmp_path / "nonexistent.keras")
    monkeypatch.setattr(abyssal_app.st, "set_page_config", lambda **kwargs: None)
    monkeypatch.setattr(abyssal_app.st, "title", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "subheader", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "info", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "warning", lambda msg: warnings.append(msg))
    monkeypatch.setattr(abyssal_app.st, "file_uploader", lambda *a, **k: None)

    abyssal_app.main()
    assert len(warnings) == 1
    assert "No trained autoencoder" in warnings[0]


def test_streamlit_app_handles_corrupt_image_gracefully(monkeypatch):
    errors = []
    monkeypatch.setattr(abyssal_app.st, "set_page_config", lambda **kwargs: None)
    monkeypatch.setattr(abyssal_app.st, "title", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "subheader", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "info", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "warning", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "error", lambda msg: errors.append(msg))
    monkeypatch.setattr(
        abyssal_app.st,
        "file_uploader",
        lambda *a, **k: io.BytesIO(b"not-a-valid-image-file"),
    )

    abyssal_app.main()
    assert len(errors) == 1
    assert "Could not read the uploaded image" in errors[0]


def test_streamlit_app_end_to_end_reconstruction_on_real_patch(monkeypatch):
    real_patch = UNLABELLED_DIR / "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_r128_c0.png"
    uploaded = io.BytesIO(real_patch.read_bytes())
    metrics = {}
    images = []

    class DummyCol:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def image(self, img, caption=""):
            images.append((img.shape, caption))

        def metric(self, label, value):
            metrics[label] = value

    monkeypatch.setattr(abyssal_app.st, "set_page_config", lambda **kwargs: None)
    monkeypatch.setattr(abyssal_app.st, "title", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "subheader", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "info", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(abyssal_app.st, "markdown", lambda *a, **k: None)
    monkeypatch.setattr(
        abyssal_app.st,
        "image",
        lambda img, caption="": images.append((img.shape, caption)),
    )
    monkeypatch.setattr(abyssal_app.st, "columns", lambda n: [DummyCol() for _ in range(n)])
    monkeypatch.setattr(abyssal_app.st, "file_uploader", lambda *a, **k: uploaded)
    monkeypatch.setattr(abyssal_app, "load_trained_model", lambda p, m: tf.keras.models.load_model(p))

    abyssal_app.main()
    assert len(images) == 2
    assert images[0][0] == (128, 128, 3)
    assert images[1][0] == (128, 128, 3)
    assert float(metrics["Mean Squared Error (MSE)"]) == pytest.approx(0.001612, abs=1e-5)
    assert float(metrics["Mean Absolute Error (MAE)"]) == pytest.approx(0.025526, abs=1e-5)
