# ABYSSAL

**Convolutional Autoencoder for Bathymetric Image Reconstruction**

---

## Project Overview & Scientific Objective

ABYSSAL is a minimal undergraduate deep learning prototype that trains a Convolutional Autoencoder on real, unlabelled GEBCO 2026 bathymetric image patches (`128 × 128` RGB PNGs) from the **Sangihe region, Indonesia** (`2.6°N–3.7°N`, `124.8°E–126.0°E`, elevation range `-4837 m` to `+1663 m`).

The scientific objective is to evaluate whether a lightweight symmetric convolutional autoencoder can compress rendered seafloor bathymetry into a compact spatial representation (`16 × 16 × 64`, 3× compression) and reconstruct the original bathymetric textures without requiring manual geological labels.

> **Important Scope Notice:** This prototype performs unsupervised image reconstruction only. It does **not** detect or classify volcanoes, assign geological labels, or predict volcanic eruptions. Because the current dataset contains only 12 patches from a single GEBCO 2026 regional grid, all outputs are strictly demonstrative and not scientifically validated.

---

## Methodology

1. **Dataset (`dataset/unlabelled/`)**
   - Uses 12 unlabelled `128 × 128` PNG patches (`4` from a `128 × 128` raster window and `8` from a `64 × 64` window resized to `128 × 128`) extracted from the regional GEBCO 2026 Sangihe GeoTIFF (`gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff.tif`) stored in `raw_data/`, with geographic and provenance metadata recorded in `dataset/metadata.csv`.
   - Splits the 12 patches deterministically (`random_state=42`, `test_size=0.25`) into **9 training patches** and **3 held-out validation patches**.
   - Applies modest horizontal-flip augmentation on the training split only (`9 → 18` training patches; configurable with `--no-augment`).
2. **Preprocessing (`preprocess.py`)**
   - Converts images to 3-channel RGB, resizes to `128 × 128` (`BILINEAR`), and normalises pixel values from `[0, 255]` to `[0.0, 1.0]` (`float32`).
   - Reused identically across training, evaluation, and Streamlit inference.
3. **Training (`train.py`)**
   - Trains the autoencoder to minimise Mean Squared Error (`mse`) between input patches and reconstructed outputs using the `adam` optimiser while tracking Mean Absolute Error (`mae`).
   - Saves the trained model to `models/abyssal_autoencoder.keras`, metadata to `models/model_metadata.json`, and loss curves to `outputs/training_history.png`.
4. **Evaluation (`evaluate.py`)**
   - Computes validation reconstruction **MSE** and **MAE** (overall and per patch) and saves a visual comparison (`Original`, `Reconstructed`, `Abs Error`) to `outputs/reconstructions.png`.
5. **Interactive Demo (`app.py`)**
   - Streamlit interface to upload a bathymetric patch and view the original image, reconstructed output, MSE, and MAE side by side.

---

## Autoencoder Architecture (`model.py`)

| Stage | Layer | Output Shape |
| --- | --- | --- |
| Input | `Input(128, 128, 3)` | `(128, 128, 3)` |
| Encoder | `Conv2D(16, 3×3, relu)` → `MaxPooling2D(2×2)` | `(64, 64, 16)` |
| Encoder | `Conv2D(32, 3×3, relu)` → `MaxPooling2D(2×2)` | `(32, 32, 32)` |
| Encoder (Bottleneck) | `Conv2D(64, 3×3, relu)` → `MaxPooling2D(2×2)` | `(16, 16, 64)` |
| Decoder | `Conv2D(64, 3×3, relu)` → `UpSampling2D(2×2)` | `(32, 32, 64)` |
| Decoder | `Conv2D(32, 3×3, relu)` → `UpSampling2D(2×2)` | `(64, 64, 32)` |
| Decoder | `Conv2D(16, 3×3, relu)` → `UpSampling2D(2×2)` | `(128, 128, 16)` |
| Output | `Conv2D(3, 3×3, sigmoid)` | `(128, 128, 3)` |

- **Trainable Parameters:** `84,035`
- **Loss:** Mean Squared Error (`mse`)
- **Metric:** Mean Absolute Error (`mae`)
- **Optimiser:** `adam`

---

## Reported Results (Demonstrative Run)

Trained for `40` epochs (`batch_size=4`, `random_state=42`, horizontal-flip augmentation enabled):

| Split | Patches | MSE | MAE |
| --- | --- | --- | --- |
| Training (Epoch 40) | 18 (9 augmented) | `0.001268` | `0.026470` |
| Validation (Held-out) | 3 | `0.000497` | `0.014640` |

**Per-Patch Validation Errors:**
- `gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_w64_r64_c0.png`: `MSE = 0.000094`, `MAE = 0.005846`
- `gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_w64_r192_c192.png`: `MSE = 0.000654`, `MAE = 0.020174`
- `gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_r0_c0.png`: `MSE = 0.000745`, `MAE = 0.017901`

Visual outputs are saved in `outputs/training_history.png`, `outputs/reconstructions.png`, and `outputs/abyssal_app_screenshot.png`.

---

## Project Structure

```text
abyssal/
    app.py
    train.py
    evaluate.py
    model.py
    preprocess.py
    prepare_dataset.py
    requirements.txt
    README.md
    raw_data/
    dataset/
        unlabelled/
        metadata.csv
    models/
    outputs/
```

---

## Setup & Usage

### 1. Create & Activate a Virtual Environment, Then Install Dependencies

From the project root directory (`abyssal/`):

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional: Extract Patches from GEBCO Grids (`prepare_dataset.py`)
Place GEBCO `.tif` or `.nc` files in `raw_data/` (original files stay untouched) and run:
```powershell
python prepare_dataset.py
```

### 3. Train the Autoencoder
```powershell
python train.py --epochs 40 --batch-size 4
```

### 4. Evaluate Reconstruction Error (MSE & MAE)
```powershell
python evaluate.py
```

### 5. Launch the Streamlit Application
```powershell
streamlit run app.py
```

---

## Limitations

1. **Very Small Dataset:** Only 12 unlabelled patches from one GEBCO 2026 regional grid are used; results demonstrate pipeline functionality only and are not scientifically validated.
2. **Unsupervised Reconstruction Only:** The autoencoder reconstructs input bathymetric textures and does not identify geological classes, detect volcanoes, or predict eruptions.
3. **2D Patch Representation:** Rendered PNG patches compress raw elevation into fixed-scale `[0, 1]` images and do not retain absolute depth units or geospatial coordinates during model inference.

---

## Data Attribution & Terms of Use

Bathymetric raster data in `raw_data/` and derived patches in `dataset/unlabelled/` are sourced from the GEBCO 2026 Grid:

> GEBCO Compilation Group (2026) GEBCO 2026 Grid (`doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa`). Available at https://www.gebco.net/

- The GEBCO Grid is placed in the public domain and may be copied, distributed, and adapted free of charge with attribution (see `raw_data/GEBCO_29_Nov_2026_ebc6d5008445/GEBCO_Grid_terms_of_use.pdf`).
- **Non-Endorsement:** Use of the GEBCO Grid in this project does not imply official status or endorsement by GEBCO, the International Hydrographic Organization (IHO), or the Intergovernmental Oceanographic Commission (IOC).
- **Navigation Disclaimer:** The GEBCO Grid and any outputs of this prototype must **not** be used for navigation or any other purpose involving safety at sea.
