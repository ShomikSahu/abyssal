"""Prepare 128x128 bathymetric PNG patches from genuine GEBCO raster datasets.

Supports GeoTIFF (.tif/.tiff) and NetCDF (.nc) bathymetric grids placed in
raw_data/. Original files are never modified. Extracted patches are saved to
dataset/unlabelled/ with full geographic and provenance metadata recorded in
dataset/metadata.csv.

Labels ('volcanic' or 'non_volcanic') are NEVER assigned automatically from
shape alone; documented geological evidence is required before moving patches
into labelled training folders via --apply-labels.
"""

import argparse
import csv
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "raw_data"
DATASET_DIR = BASE_DIR / "dataset"
UNLABELLED_DIR = DATASET_DIR / "unlabelled"
VOLCANIC_DIR = DATASET_DIR / "volcanic"
NON_VOLCANIC_DIR = DATASET_DIR / "non_volcanic"
METADATA_CSV = DATASET_DIR / "metadata.csv"

PATCH_SIZE = 128
VALID_RASTER_EXTS = (".tif", ".tiff", ".nc")
VALID_CLASSES = {"unlabelled", "volcanic", "non_volcanic"}

# Fixed elevation bounds (metres) keep image shading consistent across patches.
DEFAULT_MIN_ELEV_M = -8000.0
DEFAULT_MAX_ELEV_M = 0.0

METADATA_COLUMNS = [
    "image_filename",
    "patch_path",
    "center_lon",
    "center_lat",
    "min_lon",
    "max_lon",
    "min_lat",
    "max_lat",
    "source_dataset",
    "min_elevation_m",
    "max_elevation_m",
    "contains_above_sea_level",
    "patch_dimensions",
    "assigned_class",
    "geological_evidence",
    "data_provenance",
    "patch_hash",
]


def _find_nc_variable(dataset, candidates: Tuple[str, ...]) -> Optional[str]:
    """Return the first matching variable name in a NetCDF dataset."""
    lowered = {name.lower(): name for name in dataset.variables}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def load_geotiff(
    file_path: Path,
) -> Tuple[np.ndarray, Callable[[int, int, int, int], Tuple[float, float, float, float]], float, float, str]:
    """Load band 1 from a GEBCO GeoTIFF in read-only mode."""
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "rasterio is required to read GeoTIFF files. "
            "Run 'pip install -r requirements.txt' first."
        ) from exc

    with rasterio.open(file_path, "r") as src:
        elevation = src.read(1).astype(np.float32)
        if src.nodata is not None:
            elevation[np.isclose(elevation, float(src.nodata))] = np.nan
        elevation[~np.isfinite(elevation)] = np.nan

        transform = src.transform
        crs_str = str(src.crs) if src.crs else "Unknown CRS"
        dlon = float(transform.a)
        dlat = float(transform.e)

        def bounds_fn(r0: int, r1: int, c0: int, c1: int) -> Tuple[float, float, float, float]:
            x0, y0 = transform * (c0, r0)
            x1, y1 = transform * (c1, r1)
            return min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)

    return elevation, bounds_fn, dlon, dlat, crs_str


def load_netcdf(
    file_path: Path,
) -> Tuple[np.ndarray, Callable[[int, int, int, int], Tuple[float, float, float, float]], float, float, str]:
    """Load 2D elevation and coordinates from a GEBCO NetCDF file."""
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read NetCDF files. "
            "Run 'pip install -r requirements.txt' first."
        ) from exc

    with netCDF4.Dataset(file_path, mode="r") as ds:
        elev_name = _find_nc_variable(ds, ("elevation", "z", "bathymetry", "depth", "band1"))
        lat_name = _find_nc_variable(ds, ("lat", "latitude", "y"))
        lon_name = _find_nc_variable(ds, ("lon", "longitude", "x"))

        if not elev_name or not lat_name or not lon_name:
            raise ValueError(
                f"Could not locate elevation/lat/lon variables in {file_path.name}. "
                f"Found variables: {list(ds.variables.keys())}"
            )

        raw_elev = ds.variables[elev_name][:]
        if np.ma.isMaskedArray(raw_elev):
            elevation = raw_elev.filled(np.nan).astype(np.float32)
        else:
            elevation = np.asarray(raw_elev, dtype=np.float32)

        elevation = np.squeeze(elevation)
        if elevation.ndim != 2:
            raise ValueError(f"Expected 2D elevation grid in {file_path.name}, got {elevation.shape}")

        elevation[~np.isfinite(elevation)] = np.nan
        lat = np.asarray(ds.variables[lat_name][:], dtype=np.float64)
        lon = np.asarray(ds.variables[lon_name][:], dtype=np.float64)

        # Ensure north is at row 0 to match GeoTIFF/PNG orientation.
        if lat[0] < lat[-1]:
            elevation = np.flipud(elevation)
            lat = lat[::-1]

        dlon = float(np.median(np.diff(lon))) if len(lon) > 1 else 0.0041667
        dlat = float(np.median(np.diff(lat))) if len(lat) > 1 else -0.0041667
        crs_str = str(getattr(ds, "Conventions", "CF/EPSG:4326 (assumed)"))

        def bounds_fn(r0: int, r1: int, c0: int, c1: int) -> Tuple[float, float, float, float]:
            sub_lon = lon[c0:c1]
            sub_lat = lat[r0:r1]
            half_x = abs(dlon) / 2.0
            half_y = abs(dlat) / 2.0
            return (
                float(np.min(sub_lon) - half_x),
                float(np.max(sub_lon) + half_x),
                float(np.min(sub_lat) - half_y),
                float(np.max(sub_lat) + half_y),
            )

    return elevation, bounds_fn, dlon, dlat, crs_str


def load_gebco_raster(file_path: Path):
    """Dispatch GeoTIFF or NetCDF loading by file extension."""
    suffix = file_path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        return load_geotiff(file_path)
    if suffix == ".nc":
        return load_netcdf(file_path)
    raise ValueError(f"Unsupported file format: {file_path.name}")


def render_bathymetry_patch(
    patch: np.ndarray,
    dlon: float,
    dlat: float,
    center_lat: float,
    min_elev_m: float,
    max_elev_m: float,
) -> Image.Image:
    """Render an elevation window to a consistent 128x128 hillshade+depth RGB PNG."""
    # Convert degree spacing to approximate metres so slopes are realistic.
    if abs(dlon) < 1.0 and abs(dlat) < 1.0 and -90.0 <= center_lat <= 90.0:
        dx_m = max(abs(dlon) * 111320.0 * np.cos(np.radians(center_lat)), 1.0)
        dy_m = max(abs(dlat) * 111320.0, 1.0)
    else:
        dx_m = max(abs(dlon), 1.0)
        dy_m = max(abs(dlat), 1.0)

    grad_y, grad_x = np.gradient(patch, dy_m, dx_m)
    slope = np.arctan(np.hypot(grad_x, grad_y))
    aspect = np.arctan2(-grad_x, grad_y)

    # Fixed illumination (NW azimuth 315 deg, altitude 45 deg) across all patches.
    azimuth_rad = np.radians(315.0)
    altitude_rad = np.radians(45.0)
    hillshade = (
        np.sin(altitude_rad) * np.cos(slope)
        + np.cos(altitude_rad) * np.sin(slope) * np.cos(azimuth_rad - aspect)
    )
    hillshade = np.clip(hillshade, 0.0, 1.0)

    # Fixed-scale depth normalisation preserves true relief differences.
    norm_depth = np.clip((patch - min_elev_m) / (max_elev_m - min_elev_m), 0.0, 1.0)
    combined = np.clip(0.6 * hillshade + 0.4 * norm_depth, 0.0, 1.0)
    gray_u8 = (combined * 255.0).astype(np.uint8)
    rgb_u8 = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)

    # Pillow infers RGB from (H, W, 3) uint8 without the deprecated mode argument.
    image = Image.fromarray(rgb_u8)
    if image.size != (PATCH_SIZE, PATCH_SIZE):
        image = image.resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BILINEAR)
    return image


def compute_patch_hash(patch: np.ndarray) -> str:
    """Compute a deterministic SHA-256 hash of a patch's rounded elevation values."""
    quantized = np.round(patch, decimals=2).astype(np.float32)
    return hashlib.sha256(quantized.tobytes()).hexdigest()[:16]


def _source_identifier(raster_path: Path) -> Tuple[str, str]:
    """Return a clean source_dataset label and filename-safe unique identifier."""
    try:
        rel_path = raster_path.resolve().relative_to(RAW_DATA_DIR.resolve())
        source_dataset = rel_path.as_posix()
        parts = rel_path.with_suffix("").parts
        source_id = "_".join(parts).replace(" ", "_")
    except ValueError:
        source_dataset = raster_path.name
        source_id = raster_path.stem.replace(" ", "_")
    return source_dataset, source_id


def _infer_above_sea_level(row: Dict[str, str]) -> str:
    """Backfill contains_above_sea_level for older metadata rows if missing."""
    existing = row.get("contains_above_sea_level", "").strip()
    if existing in ("True", "False"):
        return existing
    try:
        return "True" if float(row.get("max_elevation_m", "-1")) >= 0.0 else "False"
    except ValueError:
        return ""


def load_existing_metadata() -> Tuple[List[Dict[str, str]], set, set]:
    """Read existing metadata.csv rows, known hashes, and known filenames."""
    if not METADATA_CSV.exists():
        return [], set(), set()

    with METADATA_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for raw_row in reader:
            row = {col: raw_row.get(col, "") for col in METADATA_COLUMNS}
            row["contains_above_sea_level"] = _infer_above_sea_level(raw_row)
            rows.append(row)

    known_hashes = {row["patch_hash"] for row in rows if row.get("patch_hash")}
    known_filenames = {row["image_filename"] for row in rows if row.get("image_filename")}
    return rows, known_hashes, known_filenames


def save_metadata(rows: List[Dict[str, str]]) -> None:
    """Write all patch metadata rows to dataset/metadata.csv."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with METADATA_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def extract_patches(
    input_files: List[Path],
    window_size: int,
    stride: int,
    min_elev_m: float,
    max_elev_m: float,
    allow_land: bool,
    reject_above_sea_level: bool,
) -> None:
    """Extract valid patches, render as 128x128 PNGs in dataset/unlabelled/, and log metadata."""
    UNLABELLED_DIR.mkdir(parents=True, exist_ok=True)
    VOLCANIC_DIR.mkdir(parents=True, exist_ok=True)
    NON_VOLCANIC_DIR.mkdir(parents=True, exist_ok=True)

    rows, known_hashes, known_filenames = load_existing_metadata()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    stats = {
        "saved": 0,
        "missing_nan": 0,
        "pure_land": 0,
        "above_sea_level": 0,
        "flat": 0,
        "duplicate": 0,
    }

    for raster_path in input_files:
        source_dataset, source_id = _source_identifier(raster_path)
        print(f"Processing GEBCO file: {source_dataset}")
        elevation, bounds_fn, dlon, dlat, crs_str = load_gebco_raster(raster_path)
        n_rows, n_cols = elevation.shape

        if n_rows < window_size or n_cols < window_size:
            print(
                f"  Skipping {source_dataset}: grid shape {n_rows}x{n_cols} is smaller "
                f"than window size {window_size}x{window_size}."
            )
            continue

        for r0 in range(0, n_rows - window_size + 1, stride):
            for c0 in range(0, n_cols - window_size + 1, stride):
                r1 = r0 + window_size
                c1 = c0 + window_size
                patch = elevation[r0:r1, c0:c1]

                # Reject patches with missing/corrupted values.
                if not np.all(np.isfinite(patch)):
                    stats["missing_nan"] += 1
                    continue

                # Reject completely flat/constant blocks (e.g., empty fill areas).
                if float(np.std(patch)) < 1e-4:
                    stats["flat"] += 1
                    continue

                min_patch_elev = float(np.min(patch))
                max_patch_elev = float(np.max(patch))
                has_above_sea_level = max_patch_elev >= 0.0

                # Reject patches containing any pixel >= 0m when strict submarine mode is enabled.
                if reject_above_sea_level and has_above_sea_level:
                    stats["above_sea_level"] += 1
                    continue

                # Reject patches that lie entirely above sea level unless opted in.
                if not allow_land and min_patch_elev >= 0.0:
                    stats["pure_land"] += 1
                    continue

                patch_hash = compute_patch_hash(patch)
                if patch_hash in known_hashes:
                    stats["duplicate"] += 1
                    continue

                min_lon, max_lon, min_lat, max_lat = bounds_fn(r0, r1, c0, c1)
                center_lon = (min_lon + max_lon) / 2.0
                center_lat = (min_lat + max_lat) / 2.0

                img = render_bathymetry_patch(
                    patch, dlon, dlat, center_lat, min_elev_m, max_elev_m
                )
                suffix = "" if window_size == PATCH_SIZE else f"_w{window_size}"
                filename = f"{source_id}{suffix}_r{r0}_c{c0}.png"
                if filename in known_filenames or (UNLABELLED_DIR / filename).exists():
                    filename = f"{source_id}{suffix}_r{r0}_c{c0}_{patch_hash[:6]}.png"

                out_path = UNLABELLED_DIR / filename
                img.save(out_path, format="PNG")

                known_hashes.add(patch_hash)
                known_filenames.add(filename)
                rows.append(
                    {
                        "image_filename": filename,
                        "patch_path": str(out_path.relative_to(BASE_DIR)),
                        "center_lon": f"{center_lon:.6f}",
                        "center_lat": f"{center_lat:.6f}",
                        "min_lon": f"{min_lon:.6f}",
                        "max_lon": f"{max_lon:.6f}",
                        "min_lat": f"{min_lat:.6f}",
                        "max_lat": f"{max_lat:.6f}",
                        "source_dataset": source_dataset,
                        "min_elevation_m": f"{min_patch_elev:.2f}",
                        "max_elevation_m": f"{max_patch_elev:.2f}",
                        "contains_above_sea_level": str(has_above_sea_level),
                        "patch_dimensions": f"{PATCH_SIZE}x{PATCH_SIZE}",
                        "assigned_class": "unlabelled",
                        "geological_evidence": "",
                        "data_provenance": (
                            f"raw_data/{source_dataset}; CRS={crs_str}; "
                            f"window={window_size}x{window_size}; "
                            f"norm=[{min_elev_m},{max_elev_m}]m; hillshade=315/45; "
                            f"extracted={timestamp}"
                        ),
                        "patch_hash": patch_hash,
                    }
                )
                stats["saved"] += 1

    save_metadata(rows)
    print("\nExtraction complete:")
    print(f"  Saved to dataset/unlabelled/:   {stats['saved']}")
    print(f"  Rejected (missing/NaN):         {stats['missing_nan']}")
    print(f"  Rejected (flat/constant):       {stats['flat']}")
    print(f"  Rejected (any pixel >= 0m):     {stats['above_sea_level']}")
    print(f"  Rejected (pure land >= 0m):     {stats['pure_land']}")
    print(f"  Rejected (duplicate):           {stats['duplicate']}")
    print(f"  Metadata CSV:                   {METADATA_CSV}")


def apply_verified_labels() -> None:
    """Move reviewed patches to volcanic/ or non_volcanic/ when evidence exists."""
    if not METADATA_CSV.exists():
        print(f"No metadata CSV found at {METADATA_CSV}. Run extraction first.")
        return

    rows, _, _ = load_existing_metadata()
    moved_count = 0
    skipped_missing_evidence = 0

    target_dirs = {
        "unlabelled": UNLABELLED_DIR,
        "volcanic": VOLCANIC_DIR,
        "non_volcanic": NON_VOLCANIC_DIR,
    }

    for row in rows:
        assigned = row.get("assigned_class", "unlabelled").strip().lower()
        evidence = row.get("geological_evidence", "").strip()

        if assigned not in VALID_CLASSES:
            print(f"Skipping {row['image_filename']}: unknown class '{assigned}'.")
            continue

        if assigned in ("volcanic", "non_volcanic") and not evidence:
            print(
                f"SKIPPED {row['image_filename']}: assigned_class='{assigned}' "
                "requires a documented entry in 'geological_evidence'."
            )
            skipped_missing_evidence += 1
            continue

        current_path = BASE_DIR / row["patch_path"]
        dest_path = target_dirs[assigned] / row["image_filename"]

        if current_path != dest_path and current_path.exists():
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current_path), str(dest_path))
            row["patch_path"] = str(dest_path.relative_to(BASE_DIR))
            moved_count += 1

    save_metadata(rows)
    print(f"\nLabel application complete. Moved {moved_count} patch(es).")
    if skipped_missing_evidence:
        print(
            f"Refused {skipped_missing_evidence} patch(es) missing documented "
            "geological_evidence."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare 128x128 PNG patches from GEBCO GeoTIFF/NetCDF grids."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to a single GEBCO .tif/.nc file (defaults to all files in raw_data/).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=PATCH_SIZE,
        help="Raster extraction window in pixels (default: 128; resized to 128x128 PNG).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Pixel stride between extracted patches (defaults to --window-size).",
    )
    parser.add_argument(
        "--min-elev",
        type=float,
        default=DEFAULT_MIN_ELEV_M,
        help="Lower elevation bound in metres for consistent image scaling.",
    )
    parser.add_argument(
        "--max-elev",
        type=float,
        default=DEFAULT_MAX_ELEV_M,
        help="Upper elevation bound in metres for consistent image scaling.",
    )
    parser.add_argument(
        "--allow-land",
        action="store_true",
        help="Keep patches that lie completely above 0m elevation.",
    )
    parser.add_argument(
        "--reject-above-sea-level",
        action="store_true",
        help="Reject patches containing any above-sea-level pixel (elevation >= 0m).",
    )
    parser.add_argument(
        "--apply-labels",
        action="store_true",
        help="Move patches with verified assigned_class and geological_evidence in metadata.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.apply_labels:
        apply_verified_labels()
        return

    if args.window_size < 8:
        raise ValueError("--window-size must be at least 8 pixels.")

    stride = args.stride if args.stride is not None else args.window_size
    if stride <= 0:
        raise ValueError("--stride must be a positive integer.")

    if args.min_elev >= args.max_elev:
        raise ValueError("--min-elev must be strictly less than --max-elev.")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.input is not None:
        if not args.input.exists():
            print(f"Input file not found: {args.input}")
            return
        input_files = [args.input]
    else:
        input_files = sorted(
            p for p in RAW_DATA_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_RASTER_EXTS
        )

    if not input_files:
        print(f"No GEBCO GeoTIFF (.tif/.tiff) or NetCDF (.nc) files found in {RAW_DATA_DIR}.")
        print("Place downloaded GEBCO subsets in raw_data/ and run this script again.")
        return

    extract_patches(
        input_files=input_files,
        window_size=args.window_size,
        stride=stride,
        min_elev_m=args.min_elev,
        max_elev_m=args.max_elev,
        allow_land=args.allow_land,
        reject_above_sea_level=args.reject_above_sea_level,
    )


if __name__ == "__main__":
    main()
