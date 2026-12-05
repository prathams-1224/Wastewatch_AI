"""Phase 0 environment, configuration, and workspace isolation tests for WasteWatch AI."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import yaml


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def _load_yaml(rel_path: str) -> dict:
    with (WORKSPACE_ROOT / rel_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_workspace_isolation() -> None:
    """Verify the current workspace is Wastewatch_AI."""
    assert WORKSPACE_ROOT.name == "Wastewatch_AI"
    assert (WORKSPACE_ROOT / "configs" / "project.yaml").is_file()
    assert (WORKSPACE_ROOT / "configs" / "dataset.yaml").is_file()


def test_required_directories_exist() -> None:
    """Verify the complete Phase 0 directory structure exists."""
    required_dirs = [
        "data/raw/wastepnoa",
        "data/raw/regulatory",
        "data/interim",
        "data/processed",
        "data/metadata",
        "data/splits",
        "ml/datasets",
        "ml/preprocessing",
        "ml/models",
        "ml/training",
        "ml/evaluation",
        "ml/inference",
        "ml/scripts",
        "geospatial/indexing",
        "geospatial/mosaicking",
        "geospatial/registration",
        "geospatial/temporal",
        "geospatial/regulatory",
        "configs",
        "models/checkpoints",
        "models/exported",
        "reports",
        "tests",
        "docs",
        "notebooks",
        "backend",
        "frontend",
    ]
    missing = [d for d in required_dirs if not (WORKSPACE_ROOT / d).is_dir()]
    assert not missing, f"Missing required directories: {missing}"


def test_project_configuration() -> None:
    """Verify core settings in configs/project.yaml."""
    cfg = _load_yaml("configs/project.yaml")
    proj = cfg["project"]
    assert proj["name"] == "WasteWatch AI"
    assert proj["study_region"] == "Spain"
    assert proj["historical_period"]["start_year"] == 2018
    assert proj["historical_period"]["end_year"] == 2023
    assert proj["historical_period"]["selected_years"] == [2018, 2019, 2020, 2021, 2022, 2023]
    assert proj["real_time_monitoring"] is False
    assert isinstance(proj["reproducibility"]["seed"], int)


def test_dataset_configuration_and_paths() -> None:
    """Verify WastePNOA paths, semantic class IDs, and annotation policy."""
    cfg = _load_yaml("configs/dataset.yaml")
    assert cfg["dataset"]["name"] == "WastePNOA"

    classes = cfg["classes"]
    assert classes == {0: "Background", 1: "Leachate pond", 2: "Waste pile"}

    assert cfg["format"]["annotation_suffixes"]["semantic_mask"] == "_gtFine_labelIds.png"
    assert cfg["annotation_policy"]["verification_required"] is True

    paths = cfg["paths"]
    assert (WORKSPACE_ROOT / paths["root"]).is_dir()
    assert (WORKSPACE_ROOT / paths["readme"]).is_file()
    assert (WORKSPACE_ROOT / paths["annotations_dir"]).is_dir()

    for year in range(2018, 2024):
        year_dir = WORKSPACE_ROOT / paths["year_dirs"][year]
        assert year_dir.is_dir(), f"Missing WastePNOA year folder: {year_dir}"


def test_relative_paths_only() -> None:
    """Verify no absolute paths are hardcoded in project or dataset configs."""
    project_cfg = _load_yaml("configs/project.yaml")
    dataset_cfg = _load_yaml("configs/dataset.yaml")

    for val in project_cfg["paths"].values():
        assert not os.path.isabs(val), f"Absolute path found in project.yaml: {val}"

    assert not os.path.isabs(dataset_cfg["paths"]["root"])
    assert not os.path.isabs(dataset_cfg["paths"]["readme"])
    assert not os.path.isabs(dataset_cfg["paths"]["annotations_dir"])
    for val in dataset_cfg["paths"]["year_dirs"].values():
        assert not os.path.isabs(val), f"Absolute path found in dataset.yaml: {val}"


def test_virtual_environment_active() -> None:
    """Verify tests are running inside the local .venv environment."""
    venv_dir = (WORKSPACE_ROOT / ".venv").resolve()
    exe_path = Path(sys.executable).resolve()
    assert venv_dir in exe_path.parents, f"Expected .venv python, got {exe_path}"


def test_audit_dependency_imports() -> None:
    """Verify all Phase 0 audit dependencies import cleanly."""
    modules = [
        "numpy",
        "pandas",
        "PIL",
        "rasterio",
        "shapely",
        "pyproj",
        "pyarrow",
        "cv2",
        "matplotlib",
        "scipy",
        "imagehash",
        "yaml",
        "tqdm",
        "pytest",
    ]
    for mod in modules:
        importlib.import_module(mod)


def test_dataset_protection_gitignore() -> None:
    """Verify .gitignore excludes sensitive data, imagery, and environment files."""
    gitignore_path = WORKSPACE_ROOT / ".gitignore"
    assert gitignore_path.is_file()
    content = gitignore_path.read_text(encoding="utf-8")
    required_patterns = [
        ".venv/",
        ".env",
        "data/raw/",
        "*.tif",
        "*.tiff",
        "*_gtFine_labelIds.png",
        "models/checkpoints/",
        "__pycache__/",
        "node_modules/",
    ]
    for pattern in required_patterns:
        assert pattern in content, f"Missing .gitignore pattern: {pattern}"


def test_no_external_project_references() -> None:
    """Verify configs and docs do not reference external local workspaces."""
    for folder in ["configs", "docs"]:
        for file_path in (WORKSPACE_ROOT / folder).glob("*"):
            if file_path.is_file():
                text = file_path.read_text(encoding="utf-8")
                assert "C:\\" not in text and "C:/" not in text, (
                    f"Hardcoded Windows drive path found in {file_path}"
                )
