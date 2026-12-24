"""Evaluation script for the ABYSSAL Convolutional Autoencoder.

Loads the saved autoencoder and reports reconstruction error (MSE and MAE) on
the held-out validation split from dataset/unlabelled/, saving a visual
comparison figure to outputs/reconstructions.png.
"""

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from preprocess import load_unlabelled_dataset

BASE_DIR = Path(__file__).resolve().parent
UNLABELLED_DIR = BASE_DIR / "dataset" / "unlabelled"
MODEL_PATH = BASE_DIR / "models" / "abyssal_autoencoder.keras"
OUTPUTS_DIR = BASE_DIR / "outputs"
RECON_PLOT_PATH = OUTPUTS_DIR / "reconstructions.png"


def _format_patch_title(filename: str) -> str:
    """Wrap long GEBCO patch filenames onto two lines so plot titles do not clip."""
    if "_w" in filename:
        prefix, rest = filename.split("_w", 1)
        return f"{prefix}\n_w{rest}"
    if "_r" in filename:
        prefix, rest = filename.rsplit("_r", 1)
        return f"{prefix}\n_r{rest}"
    return filename


def save_reconstruction_plot(
    originals: np.ndarray,
    reconstructions: np.ndarray,
    filenames: List[str],
) -> None:
    """Save a side-by-side Original vs. Reconstructed vs. Absolute Error figure."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    n_samples = len(originals)
    fig, axes = plt.subplots(n_samples, 3, figsize=(11.0, 3.3 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx in range(n_samples):
        orig = originals[idx]
        recon = reconstructions[idx]
        err = np.mean(np.abs(orig - recon), axis=-1)

        axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title(f"Original\n{_format_patch_title(filenames[idx])}", fontsize=8)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(recon)
        axes[idx, 1].set_title("Reconstructed", fontsize=8)
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(err, cmap="magma", vmin=0.0, vmax=max(float(np.max(err)), 0.05))
        axes[idx, 2].set_title(f"Abs Error (MAE={float(np.mean(err)):.4f})", fontsize=8)
        axes[idx, 2].axis("off")

    fig.suptitle(
        "ABYSSAL Validation Reconstructions (Demonstrative Small-Dataset Run)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(RECON_PLOT_PATH, dpi=150)
    plt.close(fig)


def main() -> None:
    if not MODEL_PATH.exists():
        print("No trained autoencoder found at:")
        print(f"  {MODEL_PATH}")
        print("Please run 'python train.py' before running evaluation.")
        return

    _, X_val, _, val_files = load_unlabelled_dataset(
        UNLABELLED_DIR, test_size=0.25, random_state=42
    )

    autoencoder = tf.keras.models.load_model(MODEL_PATH)
    X_recon = autoencoder.predict(X_val, verbose=0)

    overall_mse = float(np.mean((X_val - X_recon) ** 2))
    overall_mae = float(np.mean(np.abs(X_val - X_recon)))

    print("\n=== ABYSSAL Autoencoder Reconstruction Evaluation ===")
    print(f"Validation patches: {len(X_val)}")
    print(f"Validation MSE:     {overall_mse:.6f}")
    print(f"Validation MAE:     {overall_mae:.6f}")
    print("\nPer-patch reconstruction errors:")
    for name, orig, recon in zip(val_files, X_val, X_recon):
        patch_mse = float(np.mean((orig - recon) ** 2))
        patch_mae = float(np.mean(np.abs(orig - recon)))
        print(f"  - {name}: MSE={patch_mse:.6f}, MAE={patch_mae:.6f}")

    print(
        "\nNOTE: Evaluated on a small unlabelled GEBCO 2026 sample (12 total patches). "
        "Metrics reflect image reconstruction only and are demonstrative, not "
        "scientifically validated."
    )

    save_reconstruction_plot(X_val, X_recon, val_files)
    print(f"\nSaved reconstruction comparison to: {RECON_PLOT_PATH}")


if __name__ == "__main__":
    main()
