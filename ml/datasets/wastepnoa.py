"""WastePNOA dataset configuration, annotation auditing, correspondence, and lazy loader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import yaml
from PIL import Image


ANNOTATION_REGEX = re.compile(
    r"^(?P<prefix>.+)_gtFine_(?P<kind>color|instanceIds|labelIds)\.png$"
)

VALID_CLASS_IDS = {0, 1, 2}

AUDIT_STATUSES = (
    "valid_foreground_annotation",
    "valid_background_only",
    "incomplete_annotation_triplet",
    "corrupt_image",
    "corrupt_annotation",
    "image_mask_dimension_mismatch",
    "invalid_semantic_classes",
    "unresolved",
)


def load_dataset_config(config_path: str | Path = "configs/dataset.yaml") -> dict[str, Any]:
    """Load the WastePNOA YAML configuration."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def parse_annotation_filename(filename: str) -> dict[str, Any] | None:
    """Parse an annotation PNG filename into prefix, kind, and optional year."""
    name = Path(filename).name
    match = ANNOTATION_REGEX.match(name)
    if not match:
        return None
    prefix = match.group("prefix")
    year_match = re.match(r"^(?P<year>\d{4})_", prefix)
    return {
        "prefix": prefix,
        "kind": match.group("kind"),
        "year": int(year_match.group("year")) if year_match else None,
    }


def decode_png_array(png_path: Path) -> tuple[bool, np.ndarray | None, str | None]:
    """Decode a PNG file via Pillow and return (ok, array, error)."""
    try:
        with Image.open(png_path) as img:
            img.load()
            arr = np.asarray(img)
        return True, arr, None
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def audit_annotation_triplet(
    prefix: str,
    files_by_kind: dict[str, Path],
    decode_masks: bool = True,
) -> dict[str, Any]:
    """Audit a single annotation prefix for triplet completeness, PNG decoding, and semantic classes."""
    has_color = "color" in files_by_kind
    has_instance = "instanceIds" in files_by_kind
    has_label = "labelIds" in files_by_kind
    triplet_complete = has_color and has_instance and has_label

    record: dict[str, Any] = {
        "prefix": prefix,
        "has_color": has_color,
        "has_instanceIds": has_instance,
        "has_labelIds": has_label,
        "triplet_complete": triplet_complete,
        "corrupt_files": [],
        "label_width": None,
        "label_height": None,
        "label_dtype": None,
        "label_ndim": None,
        "unique_classes": [],
        "invalid_classes": [],
        "bg_pixels": 0,
        "leachate_pixels": 0,
        "waste_pixels": 0,
        "presence_category": "incomplete",
    }

    if not decode_masks:
        if triplet_complete:
            record["presence_category"] = "unchecked"
        return record

    for kind in ("color", "instanceIds", "labelIds"):
        p = files_by_kind.get(kind)
        if p is None:
            continue
        ok, arr, err = decode_png_array(p)
        if not ok or arr is None:
            record["corrupt_files"].append(f"{kind}:{err}")
            continue
        if kind == "labelIds":
            record["label_height"] = int(arr.shape[0])
            record["label_width"] = int(arr.shape[1])
            record["label_dtype"] = str(arr.dtype)
            record["label_ndim"] = int(arr.ndim)

            if arr.ndim != 2:
                record["corrupt_files"].append(f"labelIds:unexpected_ndim_{arr.ndim}")
                continue

            uniq, counts = np.unique(arr, return_counts=True)
            uniq_list = [int(v) for v in uniq]
            record["unique_classes"] = uniq_list
            invalid = [v for v in uniq_list if v not in VALID_CLASS_IDS]
            record["invalid_classes"] = invalid

            count_map = {int(u): int(c) for u, c in zip(uniq, counts)}
            record["bg_pixels"] = count_map.get(0, 0)
            record["leachate_pixels"] = count_map.get(1, 0)
            record["waste_pixels"] = count_map.get(2, 0)

    if record["corrupt_files"]:
        record["presence_category"] = "corrupt"
    elif not triplet_complete:
        record["presence_category"] = "incomplete"
    elif record["invalid_classes"]:
        record["presence_category"] = "invalid_classes"
    else:
        has_waste = record["waste_pixels"] > 0
        has_leachate = record["leachate_pixels"] > 0
        if has_waste and has_leachate:
            record["presence_category"] = "both_waste_and_leachate"
        elif has_waste:
            record["presence_category"] = "waste_only"
        elif has_leachate:
            record["presence_category"] = "leachate_only"
        else:
            record["presence_category"] = "background_only"

    return record


def classify_image_mask_status(
    image_readable: bool,
    image_width: int | None,
    image_height: int | None,
    ann_record: dict[str, Any] | None,
    archive_integrity_verified: bool,
) -> str:
    """Assign the exact Phase 1 audit status for a TIFF image and its annotation record."""
    if not image_readable:
        return "corrupt_image"

    if ann_record is None:
        if archive_integrity_verified:
            return "valid_background_only"
        return "unresolved"

    if not ann_record["triplet_complete"]:
        return "incomplete_annotation_triplet"

    if ann_record["corrupt_files"]:
        return "corrupt_annotation"

    if ann_record["invalid_classes"]:
        return "invalid_semantic_classes"

    if (
        image_width is not None
        and image_height is not None
        and (ann_record["label_width"] != image_width or ann_record["label_height"] != image_height)
    ):
        return "image_mask_dimension_mismatch"

    return "valid_foreground_annotation"


class WastePNOADataset:
    """Lightweight lazy-loading interface backed by the Phase 1 metadata inventory.

    Generates all-zero masks in memory for documented background-only samples.
    """

    def __init__(
        self,
        inventory_path: str | Path = "data/metadata/wastepnoa_inventory.parquet",
        workspace_root: str | Path = ".",
        statuses: tuple[str, ...] = ("valid_foreground_annotation", "valid_background_only"),
    ) -> None:
        import pandas as pd

        self.workspace_root = Path(workspace_root)
        inv_path = Path(inventory_path)
        if inv_path.suffix == ".parquet":
            df = pd.read_parquet(inv_path)
        else:
            df = pd.read_csv(inv_path)
        if statuses:
            df = df[df["audit_status"].isin(statuses)].reset_index(drop=True)
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = self.workspace_root / row["image_rel_path"]
        with rasterio.open(img_path) as src:
            image = src.read()

        if row["audit_status"] == "valid_background_only" or not row["label_mask_rel_path"]:
            mask = np.zeros((int(row["height"]), int(row["width"])), dtype=np.uint8)
        else:
            mask_path = self.workspace_root / row["label_mask_rel_path"]
            ok, mask_arr, err = decode_png_array(mask_path)
            if not ok or mask_arr is None:
                raise RuntimeError(f"Failed to decode mask {mask_path}: {err}")
            mask = mask_arr.astype(np.uint8)

        return {
            "prefix": row["prefix"],
            "year": int(row["year"]),
            "image": image,
            "mask": mask,
            "audit_status": row["audit_status"],
        }
