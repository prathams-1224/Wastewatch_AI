"""Framework-independent image and semantic mask loading utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image


IGNORE_INDEX = 255
VALID_CLASS_IDS = (0, 1, 2)


def _extract_rgb_and_valid(src: rasterio.DatasetReader) -> tuple[np.ndarray, np.ndarray]:
    """Extract HxWx3 uint8 RGB array and HxW boolean validity mask using colorinterp & nodata."""
    arr = src.read()
    ci = list(src.colorinterp)

    # Map RGB indices using ColorInterp if available, else default to 0, 1, 2
    r_idx = ci.index(rasterio.enums.ColorInterp.red) if rasterio.enums.ColorInterp.red in ci else 0
    g_idx = ci.index(rasterio.enums.ColorInterp.green) if rasterio.enums.ColorInterp.green in ci else 1
    b_idx = ci.index(rasterio.enums.ColorInterp.blue) if rasterio.enums.ColorInterp.blue in ci else 2
    if src.count < 3:
        raise ValueError(f"Expected at least 3 bands for RGB, got {src.count}")

    rgb = np.stack([arr[r_idx], arr[g_idx], arr[b_idx]], axis=-1)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    valid = np.ones((src.height, src.width), dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        valid &= np.isfinite(arr).all(axis=0)

    if rasterio.enums.ColorInterp.alpha in ci:
        a_idx = ci.index(rasterio.enums.ColorInterp.alpha)
        valid &= arr[a_idx] > 0
    elif src.count >= 4:
        valid &= arr[3] > 0

    if src.nodata is not None:
        if math.isnan(src.nodata):
            valid &= ~np.isnan(arr[[r_idx, g_idx, b_idx]]).any(axis=0)
        else:
            valid &= ~(arr[[r_idx, g_idx, b_idx]] == src.nodata).all(axis=0)

    return rgb, valid


def load_image_and_mask(
    image_path: str | Path,
    semantic_mask_path: str | Path | None,
    annotation_status: str,
    workspace_root: str | Path = ".",
    expected_shape: tuple[int, int] = (512, 512),
) -> dict[str, Any]:
    """Load RGB image (HxWx3 uint8) and semantic mask (HxW uint8 with ignore=255).

    Generates an all-zero mask in memory for verified background-only images.
    Rejects missing annotations that are not verified background-only.
    """
    root = Path(workspace_root)
    tif_p = root / image_path
    if not tif_p.is_file():
        raise FileNotFoundError(f"Image not found: {tif_p}")

    with rasterio.open(tif_p) as src:
        rgb, valid_mask = _extract_rgb_and_valid(src)
        geo_meta = {
            "crs": src.crs.to_string() if src.crs else None,
            "transform": src.transform,
            "bounds": src.bounds,
            "width": src.width,
            "height": src.height,
        }

    h, w, _ = rgb.shape
    if expected_shape and (h, w) != expected_shape:
        raise ValueError(f"Unexpected image shape {(h, w)}, expected {expected_shape}")

    if annotation_status == "valid_background_only":
        mask = np.zeros((h, w), dtype=np.uint8)
    elif annotation_status == "valid_foreground_annotation":
        if not semantic_mask_path:
            raise ValueError("Foreground-annotated sample requires semantic_mask_path")
        mask_p = root / semantic_mask_path
        if not mask_p.is_file():
            raise FileNotFoundError(f"Semantic mask not found: {mask_p}")
        with Image.open(mask_p) as img:
            img.load()
            mask = np.asarray(img)
        if mask.ndim != 2 or mask.shape != (h, w):
            raise ValueError(f"Mask shape {mask.shape} does not match image {(h, w)}")
        uniq = set(np.unique(mask).tolist())
        if not uniq.issubset(set(VALID_CLASS_IDS)):
            raise ValueError(f"Invalid semantic class IDs in {mask_p}: {uniq}")
        mask = mask.astype(np.uint8)
    else:
        raise ValueError(f"Sample has non-eligible annotation_status: {annotation_status}")

    # Assign ignore label 255 to invalid/transparent pixels
    mask = mask.copy()
    mask[~valid_mask] = IGNORE_INDEX

    return {
        "image": rgb,
        "mask": mask,
        "valid_mask": valid_mask,
        "geo_meta": geo_meta,
    }
