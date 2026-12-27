"""Automated tests for the ABYSSAL FastAPI backend."""

import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app

ROOT_DIR = Path(__file__).resolve().parent.parent
UNLABELLED_DIR = ROOT_DIR / "dataset" / "unlabelled"
SAMPLE_PATCH = (
    UNLABELLED_DIR / "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_r128_c0.png"
)
VALIDATION_PATCHES = [
    UNLABELLED_DIR / "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_w64_r64_c0.png",
    UNLABELLED_DIR / "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_w64_r192_c192.png",
    UNLABELLED_DIR / "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff_r0_c0.png",
]
RAW_GEOTIFF = (
    ROOT_DIR / "raw_data" / "gebco_2026_n3.7_s2.6_w124.8_e126.0_geotiff.tif"
)


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def _decode_data_url_png(data_url: str) -> Image.Image:
    prefix = "data:image/png;base64,"
    assert data_url.startswith(prefix)
    raw = base64.b64decode(data_url[len(prefix) :])
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def test_health_endpoint_reports_loaded_model(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "abyssal_autoencoder"
    assert body["input_shape"] == [128, 128, 3]
    assert body["output_shape"] == [128, 128, 3]


def test_model_info_endpoint_returns_verified_architecture(client: TestClient):
    resp = client.get("/api/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["trainable_parameters"] == 84035
    assert body["total_parameters"] == 84035
    assert body["input_shape"] == [128, 128, 3]
    assert body["output_shape"] == [128, 128, 3]
    assert body["bottleneck_shape"] == [16, 16, 64]
    assert body["loss"] == "mse"
    assert body["optimizer"] == "Adam"
    assert body["training_config"]["epochs"] == 40
    assert body["baseline_metrics"]["val_mse"] == pytest.approx(0.000497, abs=1e-6)
    assert len(body["layers"]) == 14


def test_reconstruction_on_real_patch_reproduces_baseline_metrics(client: TestClient):
    model_id_before = id(client.app.state.inference_service._model)

    with SAMPLE_PATCH.open("rb") as f:
        resp = client.post(
            "/api/reconstruction",
            files={"file": (SAMPLE_PATCH.name, f, "image/png")},
        )

    assert resp.status_code == 200
    body = resp.json()

    # Verify model was NOT reloaded per request
    assert id(client.app.state.inference_service._model) == model_id_before

    assert body["metrics"]["mse"] == pytest.approx(0.001612, abs=1e-5)
    assert body["metrics"]["mae"] == pytest.approx(0.025526, abs=1e-5)
    assert body["image_info"]["filename"] == SAMPLE_PATCH.name
    assert body["image_info"]["original_width"] == 128
    assert body["image_info"]["original_height"] == 128
    assert body["image_info"]["processed_width"] == 128
    assert body["image_info"]["processed_height"] == 128

    orig_img = _decode_data_url_png(body["original_image_base64"])
    recon_img = _decode_data_url_png(body["reconstructed_image_base64"])
    assert orig_img.size == (128, 128) and orig_img.mode == "RGB"
    assert recon_img.size == (128, 128) and recon_img.mode == "RGB"


def test_reconstruction_converts_grayscale_and_resizes_to_128(client: TestClient):
    gray = np.full((64, 96), 140, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/reconstruction",
        files={"file": ("gray_sample.png", buf, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["image_info"]["original_width"] == 96
    assert body["image_info"]["original_height"] == 64
    assert body["image_info"]["original_mode"] == "L"
    assert body["image_info"]["processed_width"] == 128
    assert body["image_info"]["processed_height"] == 128
    assert body["metrics"]["mse"] >= 0.0
    assert body["metrics"]["mae"] >= 0.0


def test_validation_patches_reproduce_baseline_aggregate_metrics(client: TestClient):
    mses, maes = [], []
    for patch_path in VALIDATION_PATCHES:
        with patch_path.open("rb") as f:
            resp = client.post(
                "/api/reconstruction",
                files={"file": (patch_path.name, f, "image/png")},
            )
        assert resp.status_code == 200
        body = resp.json()
        mses.append(body["metrics"]["mse"])
        maes.append(body["metrics"]["mae"])

    assert float(np.mean(mses)) == pytest.approx(0.000497, abs=1e-5)
    assert float(np.mean(maes)) == pytest.approx(0.014640, abs=1e-5)


@pytest.mark.parametrize(
    "fmt,ext,mime",
    [
        ("JPEG", "jpg", "image/jpeg"),
        ("BMP", "bmp", "image/bmp"),
    ],
)
def test_reconstruction_accepts_jpeg_and_bmp_rendered_images(
    client: TestClient, fmt: str, ext: str, mime: str
):
    with Image.open(SAMPLE_PATCH) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format=fmt)
        buf.seek(0)

    resp = client.post(
        "/api/reconstruction",
        files={"file": (f"sample.{ext}", buf, mime)},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["image_info"]["processed_width"] == 128
    assert body["image_info"]["processed_height"] == 128
    assert body["metrics"]["mse"] < 0.01
    assert body["metrics"]["mae"] < 0.05


def test_raw_gebco_geotiff_is_rejected_with_400_and_guidance(client: TestClient):
    with RAW_GEOTIFF.open("rb") as f:
        resp = client.post(
            "/api/reconstruction",
            files={"file": (RAW_GEOTIFF.name, f, "image/tiff")},
        )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "prepare_dataset.py" in detail
    assert "GeoTIFF" in detail

    # Even if a GeoTIFF is renamed to .png, Pillow TIFF format detection rejects it
    with RAW_GEOTIFF.open("rb") as f:
        spoofed = client.post(
            "/api/reconstruction",
            files={"file": ("renamed_geotiff.png", f, "image/png")},
        )
    assert spoofed.status_code == 400
    assert "prepare_dataset.py" in spoofed.json()["detail"]


def test_high_bit_depth_and_float_rasters_are_rejected(client: TestClient):
    # 16-bit unsigned integer PNG (mode I;16)
    arr_u16 = np.full((64, 64), 30000, dtype=np.uint16)
    buf_u16 = io.BytesIO()
    Image.fromarray(arr_u16).save(buf_u16, format="PNG")
    buf_u16.seek(0)
    resp_u16 = client.post(
        "/api/reconstruction",
        files={"file": ("depth_16bit.png", buf_u16, "image/png")},
    )
    assert resp_u16.status_code == 400
    assert "prepare_dataset.py" in resp_u16.json()["detail"]

    # 32-bit floating-point TIFF (mode F) renamed to .png
    arr_f32 = np.full((64, 64), -2500.5, dtype=np.float32)
    buf_f32 = io.BytesIO()
    Image.fromarray(arr_f32).save(buf_f32, format="TIFF")
    buf_f32.seek(0)
    resp_f32 = client.post(
        "/api/reconstruction",
        files={"file": ("float_raster.png", buf_f32, "image/png")},
    )
    assert resp_f32.status_code == 400
    assert "prepare_dataset.py" in resp_f32.json()["detail"]


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("empty.png", b""),
        ("corrupt.png", b"not-a-valid-png-stream"),
        ("notes.txt", b"plain text file"),
    ],
)
def test_invalid_uploads_return_400_without_leaking_paths(
    client: TestClient, filename: str, payload: bytes
):
    resp = client.post(
        "/api/reconstruction",
        files={"file": (filename, io.BytesIO(payload), "application/octet-stream")},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert isinstance(detail, str) and len(detail) > 0
    assert "C:\\" not in detail and "Traceback" not in detail


def test_cors_allows_local_vite_origin(client: TestClient):
    resp = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_missing_model_returns_degraded_health_and_503(tmp_path: Path):
    degraded_app = create_app(
        model_path=tmp_path / "missing_model.keras",
        metadata_path=tmp_path / "missing_meta.json",
    )
    with TestClient(degraded_app) as degraded_client:
        health = degraded_client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["status"] == "degraded"

        info = degraded_client.get("/api/model/info")
        assert info.status_code == 503
        assert "C:\\" not in info.json()["detail"]

        recon = degraded_client.post(
            "/api/reconstruction",
            files={"file": ("test.png", io.BytesIO(b"abc"), "image/png")},
        )
        assert recon.status_code == 503
