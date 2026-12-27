"""Inference service wrapping the existing ABYSSAL Keras autoencoder and preprocessing."""

from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from backend.schemas import (
    BaselineMetricsInfo,
    HealthResponse,
    ImageMetadata,
    LayerInfo,
    ModelInfoResponse,
    ReconstructionMetrics,
    ReconstructionResponse,
    TrainingConfigInfo,
)
from preprocess import IMAGE_SIZE, preprocess_pil_image

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "abyssal_autoencoder.keras"
DEFAULT_METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_IMAGE_DIMENSION = 4096

ACCEPTED_INFERENCE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
RAW_RASTER_EXTENSIONS = (".tif", ".tiff", ".nc")
ACCEPTED_IMAGE_FORMATS = {"PNG", "JPEG", "BMP"}
ACCEPTED_PIL_MODES = {"RGB", "RGBA", "L", "LA", "P"}

RAW_RASTER_ERROR_MESSAGE = (
    "Raw GeoTIFF and numerical elevation rasters are not accepted directly for "
    "inference. Convert raw GEBCO elevation grids into rendered 128x128 RGB "
    "bathymetric patches first using 'python prepare_dataset.py', then upload "
    "a rendered 8-bit PNG, JPG, JPEG, or BMP image."
)

SCOPE_NOTICE = (
    "Demonstrative undergraduate prototype trained on 12 unlabelled GEBCO 2026 "
    "bathymetric patches from the Sangihe region for unsupervised RGB image "
    "reconstruction only. It does not detect volcanoes, classify seafloor "
    "geology, predict eruptions, or reconstruct raw elevation grids."
)


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or dimension checks."""


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before a trained model is loaded."""


def _array_to_png_data_url(array_float01: np.ndarray) -> str:
    """Encode a [0.0, 1.0] float32 RGB array as a PNG base64 data URL."""
    uint8_img = (np.clip(array_float01, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(uint8_img).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _clean_shape(shape_tuple) -> List[int]:
    """Convert Keras TensorShape/tuple (dropping leading batch None) into ints."""
    return [int(d) for d in shape_tuple if d is not None]


class AbyssalInferenceService:
    """Loads the trained ABYSSAL autoencoder once and serves thread-safe inference."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self._model_path = Path(model_path)
        self._metadata_path = Path(metadata_path)
        self._model: Optional[tf.keras.Model] = None
        self._metadata: dict = {}
        self._predict_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the trained Keras model and optional training metadata once."""
        if not self._model_path.exists():
            raise FileNotFoundError("Trained model artifact is not available.")

        self._model = tf.keras.models.load_model(self._model_path)

        if self._metadata_path.exists():
            try:
                self._metadata = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._metadata = {}

    def get_health(self) -> HealthResponse:
        if self._model is None:
            return HealthResponse(status="degraded", model_loaded=False)

        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=self._model.name,
            input_shape=_clean_shape(self._model.input_shape),
            output_shape=_clean_shape(self._model.output_shape),
        )

    def get_model_info(self) -> ModelInfoResponse:
        if self._model is None:
            raise ModelNotLoadedError("Autoencoder model is not loaded.")

        layers: List[LayerInfo] = []
        for layer in self._model.layers:
            layers.append(
                LayerInfo(
                    name=layer.name,
                    layer_type=layer.__class__.__name__,
                    output_shape=_clean_shape(layer.output.shape),
                    params=int(layer.count_params()),
                )
            )

        bottleneck_layer = self._model.get_layer("enc_pool3")
        trainable_params = int(
            sum(int(np.prod(w.shape)) for w in self._model.trainable_weights)
        )

        return ModelInfoResponse(
            name=self._model.name,
            model_type=self._metadata.get("model_type", "convolutional_autoencoder"),
            architecture_summary=(
                "Symmetric 3-stage Convolutional Autoencoder (16 -> 32 -> 64 encoder "
                "filters with 2x2 MaxPooling; 64 -> 32 -> 16 decoder filters with "
                "2x2 UpSampling and 3-channel sigmoid output)."
            ),
            input_shape=_clean_shape(self._model.input_shape),
            output_shape=_clean_shape(self._model.output_shape),
            bottleneck_shape=_clean_shape(bottleneck_layer.output.shape),
            trainable_parameters=trainable_params,
            total_parameters=int(self._model.count_params()),
            loss=str(self._model.loss),
            optimizer=type(self._model.optimizer).__name__,
            metrics=["mae"],
            training_config=TrainingConfigInfo(
                dataset_source=self._metadata.get("dataset_source", "dataset/unlabelled"),
                original_train_patches=int(self._metadata.get("original_train_patches", 9)),
                fit_train_patches=int(self._metadata.get("fit_train_patches", 18)),
                val_patches=int(self._metadata.get("val_patches", 3)),
                augmented=bool(self._metadata.get("augmented", True)),
                epochs=int(self._metadata.get("epochs", 40)),
                batch_size=4,
                random_seed=42,
            ),
            baseline_metrics=BaselineMetricsInfo(
                train_mse=0.001268,
                train_mae=0.026470,
                val_mse=0.000497,
                val_mae=0.014640,
                note=(
                    "Baseline 40-epoch run on 12 Sangihe GEBCO 2026 patches (9 train, "
                    "3 validation). Validation error is lower due to spatial overlap "
                    "between 128x128 and 64x64 windows and terrain contrast asymmetry; "
                    "this does not demonstrate out-of-region generalisation."
                ),
            ),
            layers=layers,
            scope_notice=SCOPE_NOTICE,
        )

    def reconstruct_bytes(self, raw_bytes: bytes, filename: str) -> ReconstructionResponse:
        """Validate uploaded bytes, preprocess via preprocess.py, and run inference."""
        if self._model is None:
            raise ModelNotLoadedError("Autoencoder model is not loaded.")

        if not raw_bytes:
            raise ImageValidationError("Uploaded file is empty.")

        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ImageValidationError("Uploaded image exceeds the 15 MB size limit.")

        safe_name = Path(filename or "upload.png").name
        suffix = Path(safe_name).suffix.lower()
        if suffix in RAW_RASTER_EXTENSIONS:
            raise ImageValidationError(RAW_RASTER_ERROR_MESSAGE)
        if suffix and suffix not in ACCEPTED_INFERENCE_EXTENSIONS:
            raise ImageValidationError(
                "Unsupported file extension. Upload a rendered 8-bit PNG, JPG, JPEG, or BMP bathymetric patch."
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                if img.format == "TIFF":
                    raise ImageValidationError(RAW_RASTER_ERROR_MESSAGE)
                if img.format not in ACCEPTED_IMAGE_FORMATS:
                    raise ImageValidationError(
                        "Unsupported image format. Upload a rendered 8-bit PNG, JPG, JPEG, or BMP bathymetric patch."
                    )
                if img.mode not in ACCEPTED_PIL_MODES:
                    raise ImageValidationError(
                        f"Unsupported image mode '{img.mode}'. {RAW_RASTER_ERROR_MESSAGE}"
                    )
                orig_width, orig_height = img.size
                orig_mode = img.mode
                if orig_width < 1 or orig_height < 1:
                    raise ImageValidationError("Image dimensions must be positive.")
                if orig_width > MAX_IMAGE_DIMENSION or orig_height > MAX_IMAGE_DIMENSION:
                    raise ImageValidationError(
                        f"Image dimensions exceed maximum allowed ({MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION})."
                    )
                # Reuse the exact training preprocessing pipeline from preprocess.py
                orig_array = preprocess_pil_image(img)
        except ImageValidationError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError("Uploaded file is not a valid readable image.") from exc

        batch_input = np.expand_dims(orig_array, axis=0)
        with self._predict_lock:
            recon_array = self._model.predict(batch_input, verbose=0)[0]

        mse = float(np.mean((orig_array - recon_array) ** 2))
        mae = float(np.mean(np.abs(orig_array - recon_array)))

        return ReconstructionResponse(
            metrics=ReconstructionMetrics(mse=mse, mae=mae),
            image_info=ImageMetadata(
                filename=safe_name,
                original_width=orig_width,
                original_height=orig_height,
                original_mode=orig_mode,
                processed_width=IMAGE_SIZE[0],
                processed_height=IMAGE_SIZE[1],
            ),
            original_image_base64=_array_to_png_data_url(orig_array),
            reconstructed_image_base64=_array_to_png_data_url(recon_array),
            scope_notice=SCOPE_NOTICE,
        )
