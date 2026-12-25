# ABYSSAL

**Convolutional Autoencoder for Bathymetric Image Reconstruction**

---

## Project Overview & Scientific Objective

ABYSSAL is a minimal undergraduate deep learning prototype that trains a Convolutional Autoencoder on real, unlabelled GEBCO 2026 bathymetric image patches (`128 × 128` RGB PNGs) from the **Sangihe region, Indonesia** (`2.6°N–3.7°N`, `124.8°E–126.0°E`, elevation range `-4837 m` to `+1663 m`).

The scientific objective is to evaluate whether a lightweight symmetric convolutional autoencoder can compress rendered seafloor bathymetry into a compact spatial representation (`16 × 16 × 64`, 3× compression) and reconstruct the original bathymetric textures without requiring manual geological labels.

> **Important Scope Notice:** This prototype performs unsupervised image reconstruction only. It does **not** detect or classify volcanoes, assign geological labels, or predict volcanic eruptions. Because the current dataset contains only 12 patches from a single GEBCO 2026 regional grid, all outputs are strictly demonstrative and not scientifically validated.

---

## Methodology

1. **Raw Data vs. Rendered RGB Inputs (`prepare_dataset.py`)**
   - Raw GEBCO 2026 elevation grids (`raw_data/gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff.tif`, `264 × 288`, `EPSG:4326`, elevation `-4837 m` to `+1663 m`) store physical seafloor/land elevation in metres.
   - `prepare_dataset.py` renders each elevation window into a `128 × 128` 3-channel grayscale-RGB PNG using fixed NW hillshade illumination (azimuth `315°`, altitude `45°`), fixed-scale depth normalisation (`[-8000, 0] m`), a `0.6 × hillshade + 0.4 × norm_depth` blend, and `BILINEAR` resizing when `window_size != 128`.
   - The autoencoder operates on these **rendered RGB imagery patches**, not on raw numerical elevation grids.
2. **Dataset (`dataset/unlabelled/`)**
   - Contains **12 unlabelled `128 × 128` RGB PNG patches** from the Sangihe region: `4` extracted with a `128 × 128` window and `8` extracted with a `64 × 64` window resized to `128 × 128`. Geographic bounds, elevation ranges, and provenance are recorded in `dataset/metadata.csv`.
   - Splits deterministically (`random_state=42`, `test_size=0.25`) into **9 training patches** and **3 held-out validation patches**.
   - Applies horizontal-flip augmentation on the training split only (`9 → 18` training patches; configurable with `--no-augment`). Validation patches are never augmented.
3. **Preprocessing (`preprocess.py`)**
   - Converts images to 3-channel RGB, resizes to `128 × 128` (`BILINEAR`), and normalises pixel values from `[0, 255]` to `[0.0, 1.0]` (`float32`).
   - Reused identically across training, evaluation, and FastAPI inference.
4. **Training (`train.py`)**
   - Sets `tf.keras.utils.set_random_seed(42)` and trains the autoencoder to minimise Mean Squared Error (`mse`) using the `adam` optimiser while tracking Mean Absolute Error (`mae`).
   - Saves the trained model to `models/abyssal_autoencoder.keras`, metadata to `models/model_metadata.json`, and loss curves to `outputs/training_history.png`.
5. **Evaluation (`evaluate.py`)**
   - Computes validation reconstruction **MSE** and **MAE** (overall and per patch) and saves a visual comparison (`Original`, `Reconstructed`, `Abs Error`) to `outputs/reconstructions.png`.
6. **Web Application (`backend/` + `frontend/`)**
   - **FastAPI Backend (`backend/`):** Loads `models/abyssal_autoencoder.keras` once at startup and serves `GET /api/health`, `GET /api/model/info`, and `POST /api/reconstruction` using the shared `preprocess.py` pipeline.
   - **React + TypeScript Frontend (`frontend/`):** Vite-based oceanographic research workstation with Overview, Reconstruction Workspace (upload, side-by-side comparison, MSE/MAE, PNG download), Model Information, and Dataset Information sections.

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

> **Why Validation Error Is Lower Than Training Error:** The lower validation MSE/MAE does **not** prove out-of-region generalisation. Three verified factors explain it:
> 1. **Spatial overlap (leakage):** Because the 12-patch baseline combines `128 × 128` windows and `64 × 64` sub-windows from the same `264 × 288` grid before splitting at the patch level, `w64_r192_c192.png` lies 100% inside training patch `r128_c128.png`, and `r0_c0.png` shares 75% of its footprint with three `64 × 64` training patches.
> 2. **Terrain contrast asymmetry:** All 3 high-relief patches containing above-sea-level land/island topography (`r0_c128`, `r128_c0`, `r128_c128`) fell in the training split, whereas all 3 validation patches are purely submarine, including the smoothest patch in the dataset (`w64_r64_c0.png`).
> 3. **Epoch-averaged vs. end-of-epoch evaluation:** Keras reports epoch-40 training loss averaged across mini-batches while weights are still updating (`0.001268`), whereas validation loss is computed once after epoch-40 updates complete (evaluating the final saved weights on the 9 training patches gives `MSE = 0.000771`, `MAE = 0.017164`).

---

## Project Structure

```text
abyssal/
    train.py
    evaluate.py
    model.py
    preprocess.py
    prepare_dataset.py
    requirements.txt
    README.md
    backend/
        main.py
        routes.py
        inference.py
        schemas.py
    frontend/
        package.json
        vite.config.ts
        src/
            App.tsx
            api.ts
            types.ts
            styles.css
            App.test.tsx
    tests/
        test_abyssal.py
        test_backend_api.py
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

### 5. Run the Web Application (FastAPI Backend + React Frontend)

**Terminal 1 — Start the FastAPI backend (`http://localhost:8000`):**
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Install frontend dependencies and start the Vite dev server (`http://localhost:5173`):**
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. To point the frontend at a custom backend URL, set `VITE_API_BASE_URL` (defaults to `http://localhost:8000`).

### 6. Run the Automated Test Suites

**Python & FastAPI Backend Tests:**
```powershell
pip install pytest httpx
pytest -v
```

**React Frontend Tests, Type Checking & Production Build:**
```powershell
cd frontend
npm run typecheck
npm test
npm run build
```

---

## Reproducibility Notes

- **Verified Environment:** Tested on Windows with Python `3.12.10` and TensorFlow `2.18.1` (see `requirements.txt` for pinned version ranges).
- **Determinism:** Dataset splitting uses `random_state=42` (`test_size=0.25`) and training sets `tf.keras.utils.set_random_seed(42)`.
- **Hardware Caveat:** Exact bitwise reproducibility across different CPUs, GPUs, operating systems, or oneDNN instruction sets is not guaranteed; minor floating-point variations may occur when retraining from scratch. Saved-model inference on identical hardware is deterministic.

---

## Limitations

1. **Very Small, Geographically Restricted Dataset:** Only 12 unlabelled patches from a single GEBCO 2026 regional grid (`Sangihe region`) are used; results demonstrate pipeline functionality only and are not scientifically validated.
2. **Spatial Overlap Between Splits:** Combining `128 × 128` and `64 × 64` windows from the same regional raster with a patch-level random split causes geographic overlap between training and validation patches, making validation metrics optimistic.
3. **Unsupervised Reconstruction Only:** The autoencoder reconstructs input bathymetric textures and does **not** identify geological classes, detect submarine volcanoes, or predict volcanic eruptions.
4. **2D Rendered RGB Inputs:** Rendered PNG patches compress raw elevation into `[0, 1]` hillshaded RGB images and do not retain absolute depth units (metres) or geospatial coordinates during model inference.

---

## Future Research Directions

The following extensions are intentionally out of scope for this undergraduate prototype:

1. **Multi-Region Sampling & Spatially Disjoint Splits:** Collect bathymetric grids across multiple ocean basins and enforce non-overlapping geographic blocks between training, validation, and test sets.
2. **Direct Elevation-Grid Modelling:** Train models directly on physical bathymetric elevation arrays (in metres) rather than hillshaded RGB renderings.
3. **Verified Geological Ground Truth:** Incorporate peer-reviewed submarine volcano catalogues or multibeam survey labels before attempting any supervised classification or geological feature detection.

---

## Data Attribution & Terms of Use

Bathymetric raster data in `raw_data/` and derived patches in `dataset/unlabelled/` are sourced from the GEBCO 2026 Grid:

> GEBCO Compilation Group (2026) GEBCO 2026 Grid (`doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa`). Available at https://www.gebco.net/

- The GEBCO Grid is placed in the public domain and may be copied, distributed, and adapted free of charge with attribution (see `raw_data/GEBCO_29_Nov_2026_ebc6d5008445/GEBCO_Grid_terms_of_use.pdf`).
- **Non-Endorsement:** Use of the GEBCO Grid in this project does not imply official status or endorsement by GEBCO, the International Hydrographic Organization (IHO), or the Intergovernmental Oceanographic Commission (IOC).
- **Navigation Disclaimer:** The GEBCO Grid and any outputs of this prototype must **not** be used for navigation or any other purpose involving safety at sea.
