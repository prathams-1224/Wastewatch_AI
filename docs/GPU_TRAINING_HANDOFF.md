# GPU Training Handoff Checklist

> **Important:** Cloning the Git repository alone will **not** restore gitignored raw datasets (`data/raw/`), generated metadata (`data/metadata/`), or frozen splits (`data/splits/`). Transfer of WastePNOA must comply with authorized researcher access conditions.

## 1. Files & Folders to Transfer
- **Tracked Source & Configs:** `ml/`, `geospatial/`, `configs/` (`project.yaml`, `dataset.yaml`, `geospatial.yaml`, `splits.yaml`, `preprocessing.yaml`, `training_candidates.yaml`, `evaluation.yaml`, `models/*.yaml`, `training/*.yaml`), `tests/`, `docs/`, `requirements-audit.txt`, `requirements-ml.txt`, `requirements-ml-cpu.txt`.
- **Raw Dataset (Local Copy Only, Never Push to GitHub):**
  - `data/raw/wastepnoa/2018/2018/` .. `2023/2023/` (`15,071` TIFFs)
  - `data/raw/wastepnoa/annotations/annotations/` (`10,698` PNGs)
  - `data/raw/wastepnoa/README.txt`
- **Frozen Metadata & Splits (Do Not Copy `.venv/` or `__pycache__/`):**
  - `data/metadata/master_sample_manifest.parquet`, `excluded_samples.csv`, `dataset_integrity_manifest.csv`
  - `data/splits/spatial_{train,validation,test}.csv`
  - `data/splits/temporal_{known,unseen}_site_{train,validation,test}.csv`
  - `data/splits/multitemporal_test_pairs.csv`

## 2. Target GPU Laptop Setup Sequence
1. Run `python ml/scripts/audit_training_hardware.py` on the target laptop to inspect OS, CPU, RAM, disk, NVIDIA driver, `nvidia-smi`, and VRAM. **Do not install PyTorch CUDA until the actual GPU and driver are verified.**
2. Create a fresh Python `3.12.6` virtual environment (`.venv`).
3. Install `requirements-ml.txt` plus the CUDA-matched `torch` and `torchvision` wheels from `https://pytorch.org/get-started/locally/`.
4. Verify `dataset_integrity_manifest.csv` checksums and run `pytest -v`.
