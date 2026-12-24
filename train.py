"""Training script for the ABYSSAL Convolutional Autoencoder prototype.

Loads unlabelled GEBCO-derived bathymetric patches from dataset/unlabelled/,
trains the autoencoder to reconstruct input images, saves the model under
models/, and plots training and validation MSE and MAE curves.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from model import build_autoencoder_model
from preprocess import augment_training_patches, load_unlabelled_dataset

BASE_DIR = Path(__file__).resolve().parent
UNLABELLED_DIR = BASE_DIR / "dataset" / "unlabelled"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODELS_DIR / "abyssal_autoencoder.keras"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
HISTORY_PLOT_PATH = OUTPUTS_DIR / "training_history.png"


def save_training_plots(history: tf.keras.callbacks.History) -> None:
    """Plot and save training vs. validation MSE loss and MAE curves."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.history["loss"]) + 1)

    fig, (ax_mse, ax_mae) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax_mse.plot(epochs, history.history["loss"], marker="o", markersize=3, label="Train MSE")
    ax_mse.plot(epochs, history.history["val_loss"], marker="s", markersize=3, label="Validation MSE")
    ax_mse.set_title("Reconstruction Loss (MSE)")
    ax_mse.set_xlabel("Epoch")
    ax_mse.set_ylabel("Mean Squared Error")
    ax_mse.grid(True, linestyle="--", alpha=0.5)
    ax_mse.legend()

    ax_mae.plot(epochs, history.history["mae"], marker="o", markersize=3, label="Train MAE")
    ax_mae.plot(epochs, history.history["val_mae"], marker="s", markersize=3, label="Validation MAE")
    ax_mae.set_title("Reconstruction Error (MAE)")
    ax_mae.set_xlabel("Epoch")
    ax_mae.set_ylabel("Mean Absolute Error")
    ax_mae.grid(True, linestyle="--", alpha=0.5)
    ax_mae.legend()

    fig.suptitle(
        "ABYSSAL Autoencoder Training History (Demonstrative Small-Dataset Run)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(HISTORY_PLOT_PATH, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train the ABYSSAL Convolutional Autoencoder on unlabelled patches."
    )
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Mini-batch size.")
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable modest horizontal-flip augmentation on the training split.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(42)

    X_train, X_val, train_files, val_files = load_unlabelled_dataset(
        UNLABELLED_DIR, test_size=0.25, random_state=42
    )

    if args.no_augment:
        X_train_fit = X_train
    else:
        X_train_fit = augment_training_patches(X_train)

    print("=" * 70)
    print("ABYSSAL Convolutional Autoencoder Training")
    print(f"Source folder:            {UNLABELLED_DIR}")
    print(f"Original train patches:   {len(X_train)}")
    print(f"Train patches (fit):      {len(X_train_fit)} (augmented={not args.no_augment})")
    print(f"Validation patches:       {len(X_val)}")
    print("NOTE: This prototype uses a very small unlabelled GEBCO 2026 sample.")
    print("Results are demonstrative only and not scientifically validated.")
    print("=" * 70)

    autoencoder = build_autoencoder_model(input_shape=(128, 128, 3))
    autoencoder.summary()

    history = autoencoder.fit(
        X_train_fit,
        X_train_fit,
        validation_data=(X_val, X_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    autoencoder.save(MODEL_PATH)

    metadata = {
        "model_type": "convolutional_autoencoder",
        "dataset_source": "dataset/unlabelled",
        "original_train_patches": int(len(X_train)),
        "fit_train_patches": int(len(X_train_fit)),
        "val_patches": int(len(X_val)),
        "augmented": bool(not args.no_augment),
        "epochs": int(args.epochs),
        "train_files": train_files,
        "val_files": val_files,
        "note": (
            "Demonstrative prototype trained on a small unlabelled GEBCO 2026 "
            "regional dataset; not scientifically validated."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    save_training_plots(history)

    print("\nTraining complete.")
    print(f"Final train MSE:      {history.history['loss'][-1]:.6f}")
    print(f"Final validation MSE: {history.history['val_loss'][-1]:.6f}")
    print(f"Final train MAE:      {history.history['mae'][-1]:.6f}")
    print(f"Final validation MAE: {history.history['val_mae'][-1]:.6f}")
    print(f"Saved model to:       {MODEL_PATH}")
    print(f"Saved plot to:        {HISTORY_PLOT_PATH}")


if __name__ == "__main__":
    main()
