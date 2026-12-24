"""Preprocessing utilities for the ABYSSAL bathymetric autoencoder prototype.

Resizes bathymetric image patches to 128x128 RGB, normalises pixel values to
[0.0, 1.0], loads unlabelled patches from dataset/unlabelled/, and splits them
deterministically into training and validation subsets.
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

IMAGE_SIZE: Tuple[int, int] = (128, 128)
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def preprocess_pil_image(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to a normalised 128x128x3 float32 array in [0.0, 1.0]."""
    rgb_image = image.convert("RGB")
    resized_image = rgb_image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixel_array = np.asarray(resized_image, dtype=np.float32)
    return pixel_array / 255.0


def preprocess_image_file(file_path: Path) -> np.ndarray:
    """Open an image file from disk and return its preprocessed array."""
    with Image.open(file_path) as img:
        return preprocess_pil_image(img)


def load_unlabelled_dataset(
    unlabelled_dir: Path,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Load unlabelled bathymetric patches and split into train and validation sets."""
    if not unlabelled_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {unlabelled_dir}. "
            "Ensure bathymetric PNG patches are in dataset/unlabelled/."
        )

    image_paths = sorted(
        p for p in unlabelled_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )

    if len(image_paths) < 2:
        raise ValueError(
            f"Found {len(image_paths)} image(s) in {unlabelled_dir}. "
            "At least 2 images are required for a train/validation split."
        )

    images = np.array([preprocess_image_file(p) for p in image_paths], dtype=np.float32)
    filenames = [p.name for p in image_paths]

    X_train, X_val, train_files, val_files = train_test_split(
        images,
        filenames,
        test_size=test_size,
        random_state=random_state,
    )

    return X_train, X_val, train_files, val_files


def augment_training_patches(images: np.ndarray) -> np.ndarray:
    """Apply modest horizontal-flip augmentation to double a small training set."""
    flipped = images[:, :, ::-1, :]
    return np.concatenate([images, flipped], axis=0)
