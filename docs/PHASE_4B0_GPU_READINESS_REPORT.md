# Phase 4B.0 — GPU Laptop Environment and Dataset Readiness Audit Report

**Project:** WasteWatch AI  
**Audit Date:** 2026-12-05  
**Git Branch / Commit:** `main` @ `af42149` (`Complete Phase 4A - Ready for GPU training`)  
**Overall Readiness Verdict:** **PASS WITH CONDITIONS** *(GPU hardware and transferred WastePNOA data/splits are ready; `.venv` ML/CUDA packages must be installed, and external sibling dataset path resolution + CRLF line endings must be resolved with user approval before Phase 4B training.)*

---

## Executive Summary of Audit Verdicts

| Audit Dimension | Verdict | Summary Rationale |
| :--- | :--- | :--- |
| 1. Hardware & GPU Availability | **PASS WITH CONDITIONS** | `NVIDIA GeForce RTX 4060 Laptop GPU` (`8,188 MiB` VRAM, driver `560.94`, CUDA `12.6`), `i7-13650HX` (`20` threads), `23.73 GiB` RAM, `135.35 GiB` free disk. Idle `P3` state shows `35.00 W` current power limit (`140.00 W` max) — verify AC power & Performance mode before training. |
| 2. Python & Git Environment | **FAIL** *(Action Required)* | Git `2.55.0.windows.2` repo is clean on `main`, and `.venv/` (`Python 3.12.10`) exists, but `.venv/` contains only `pip 26.3` (no `torch`, CUDA wheels, or `requirements-ml.txt` packages installed) and default shell `PATH` points to `Python 3.11.9`. |
| 3. Dataset Integrity & Correspondence | **PASS** | All `15,071` `.tif` images (2018–2023 nested `<year>/<year>` folders) and `10,698` `.png` annotations (`3,566` triplets; `2,055` in-scope) verified on disk in `../wastewatch_data/` with `0` missing files or size mismatches. |
| 4. Dataset Path Validation | **FAIL** *(Blocker Until Resolved)* | `configs/dataset.yaml`, `configs/training/*.yaml`, `ml/scripts/train_segmentation.py`, and frozen CSVs expect `data/...` inside `Wastewatch_AI/`, which does not exist because the dataset resides in sibling directory `../wastewatch_data/`. |
| 5. Frozen Split & Checksum Verification | **PASS WITH CONDITIONS** | All `10` frozen split CSVs and `master_sample_manifest.parquet` (`11/11` data files) match `dataset_integrity_manifest.csv` byte-for-byte (`SHA-256`). `7/7` YAML configs match content but fail raw `SHA-256` due to Windows Git `core.autocrlf=true` (`LF` -> `CRLF`). |
| 6. GPU Training Compatibility | **PASS** | `RTX 4060 Laptop GPU` (`7,957 MiB` free VRAM, Ada Lovelace `sm_89`) supports FP16/BF16 AMP training at full `512x512` resolution for both `SegFormer-B0` and `U-Net ResNet34` with `batch_size=8` (or `4`) and gradient accumulation. |
| 7. Lightweight Environment Checks | **PASS WITH CONDITIONS** | `ml/scripts/audit_training_hardware.py` and `42`-file Python AST syntax check passed in `.venv`. `pytest` could not run in `.venv` because `requirements-audit.txt` / `requirements-ml.txt` are not yet installed. |

---

## 1. Hardware Specifications

| Component | Observed Specification | Status / Notes |
| :--- | :--- | :--- |
| **Operating System** | Microsoft Windows 11 (`OSVersion: 10.0.26300.0`, Build `26300.9974`, DisplayVersion `26H2`, `CoreSingleLanguage`; `platform.platform() = Windows-11-10.0.26300-SP0`) | **PASS** *(Registry `ProductName` reports `Windows 10 Home Single Language`, standard on Windows 11 builds)* |
| **CPU** | `13th Gen Intel(R) Core(TM) i7-13650HX` (`Intel64 Family 6 Model 183 Stepping 1`, `~2803 MHz` nominal) | **PASS** |
| **Logical Processors** | `20` | **PASS** |
| **System RAM (Total / Available)** | `25,480,257,536` bytes (`23.73 GiB`) total / `10,275,741,696` bytes (`9.57 GiB`) free at audit time | **PASS WITH CONDITIONS** *(Close heavy background apps if using `num_workers >= 4`)* |
| **GPU Model** | `NVIDIA GeForce RTX 4060 Laptop GPU` (Ada Lovelace, Compute Capability `8.9`, PCIe Gen4 `8x`, Device ID `0x28E010DE`) | **PASS** |
| **Dedicated GPU VRAM** | `8,188 MiB` total / `7,957 MiB` free / `231 MiB` WDDM reserved / `0 MiB` compute used | **PASS** |
| **NVIDIA Driver Version** | `560.94` (Driver Model: `WDDM`) | **PASS** |
| **Driver-Reported Max CUDA** | `12.6` (reported by `nvidia-smi`) | **PASS** |
| **`nvidia-smi` Availability** | Available (`1` GPU attached, `42 C`, idle `P3` state) | **PASS WITH CONDITIONS** *(Current Power Limit `35.00 W` vs Default `55.00 W` / Max `140.00 W`; `SW Power Cap: Active`, `SW Thermal Slowdown: Active` observed in idle `P3` — confirm AC adapter & Performance power mode before training)* |
| **System CUDA Toolkit (`nvcc`)** | Not installed / not on `PATH` (`CUDA_PATH` unset) | **INFO** *(Optional — PyTorch CUDA wheels bundle required CUDA runtime libraries)* |
| **Available Disk Space (`Drive C:`)** | `509,722,226,688` bytes (`474.71 GiB`) total / `145,330,757,632` bytes (`135.35 GiB`) free (`135.26 GiB` via `audit_training_hardware.py`) | **PASS** *(Sufficient for PyTorch CUDA wheels, Hugging Face/SMP pretrained weights, and checkpoints)* |

---

## 2. Python & Git Environment Status

### 2.1 Git & Repository State
- **Git Version:** `git version 2.55.0.windows.2`
- **Branch & Remote Tracking:** `main` tracking `origin/main` at commit `af42149` (`Complete Phase 4A - Ready for GPU training`)
- **Working Tree:** Clean (`nothing to commit, working tree clean`; `83` tracked files; `.venv/` gitignored)
- **Git Line-Ending Setting:** `core.autocrlf = true` (caused tracked YAML configs to check out with `CRLF` on Windows; see Section 5 & Section 8)

### 2.2 Python Installations & Virtual Environment
- **Project Virtual Environment (`.venv/`):** **EXISTS, INCOMPLETE**
  - Location: `.venv/` (relative to `Wastewatch_AI` root)
  - Python Version: `Python 3.12.10` (base executable in `Python312` AppData installation; `include-system-site-packages = false`)
  - `pip` Version: `pip 26.3`
  - Installed Packages: **`pip 26.3` only** (`0` project dependencies installed; PyTorch not installed)
  - Activation Status: **Not activated** in current shell (`VIRTUAL_ENV` unset)
- **System / Global Python Installations Found on Machine:**
  - Default `PATH` Python: `Python 3.11.9` (`pip 24.0`) — contains unrelated global packages (`tensorflow 2.21.0`, `keras 3.14.1`, `pytest 9.1.1`, etc.); **no `torch`**, **no `rasterio`**
  - Base `Python 3.12.10` (`pip 25.3`) — contains geospatial packages (`geopandas 1.1.1`, `shapely 2.1.2`, etc.); **no `torch`**, **no `rasterio`**
- **PyTorch Status Across All Checked Environments:** `torch_installed = false`, `cuda_available = false`. No CPU-only or GPU-enabled PyTorch is installed anywhere yet.
- **Note:** Always invoke `.venv` explicitly (`.\.venv\Scripts\python.exe`) or activate `.\.venv\Scripts\Activate.ps1` so commands do not fall back to global `Python 3.11.9`.

---

## 3. Dataset Integrity Results (`../wastewatch_data/`)

All dataset files were audited read-only in the sibling `../wastewatch_data/` directory without modification.

### 3.1 Aerial Imagery (`../wastewatch_data/raw/wastepnoa/<year>/<year>/`)
| Year | Directory Path (Relative to `Wastewatch_AI`) | Expected TIFFs | Verified TIFFs | Non-TIFF Files | Size (Bytes) | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| 2018 | `../wastewatch_data/raw/wastepnoa/2018/2018` | 3,023 | 3,023 | 0 | 3,180,304,534 | **PASS** |
| 2019 | `../wastewatch_data/raw/wastepnoa/2019/2019` | 987 | 987 | 0 | 1,038,338,322 | **PASS** |
| 2020 | `../wastewatch_data/raw/wastepnoa/2020/2020` | 2,264 | 2,264 | 0 | 2,381,813,872 | **PASS** |
| 2021 | `../wastewatch_data/raw/wastepnoa/2021/2021` | 4,064 | 4,064 | 0 | 4,275,498,688 | **PASS** |
| 2022 | `../wastewatch_data/raw/wastepnoa/2022/2022` | 2,407 | 2,407 | 0 | 2,532,243,590 | **PASS** |
| 2023 | `../wastewatch_data/raw/wastepnoa/2023/2023` | 2,326 | 2,326 | 0 | 2,447,046,620 | **PASS** |
| **Total** | `../wastewatch_data/raw/wastepnoa/` | **15,071** | **15,071** | **0** | **15,855,245,626** | **PASS** |

- `../wastewatch_data/raw/wastepnoa/README.txt`: Present (`2,670` bytes).
- `../wastewatch_data/raw/regulatory/`: Directory exists and contains `0` files (expected per Phase 2/3 regulatory status).

### 3.2 Shared Annotations (`../wastewatch_data/raw/wastepnoa/annotations/annotations/`)
- **Total PNG Files:** `10,698` (`27,456,760` bytes), `0` unexpected files.
- **Suffix Breakdown:** `3,566` `_gtFine_color.png`, `3,566` `_gtFine_instanceIds.png`, `3,566` `_gtFine_labelIds.png`.
- **Period Breakdown:**
  - Selected period (`2018–2023`): `2,055` complete triplets (`0` incomplete).
  - Out-of-scope (`2013–2017`): `1,511` complete triplets (`0` incomplete).

### 3.3 Metadata & Image–Mask Correspondence
- **Metadata Directory (`../wastewatch_data/metadata/`):** All `32` transferred metadata files are present (`wastepnoa_inventory.csv`, `wastepnoa_inventory.parquet`, `wastepnoa_audit.json`, `wastepnoa_annotation_audit.json`, `master_sample_manifest.parquet`, `excluded_samples.csv`, `split_statistics.json`, `split_leakage_audit.json`, `dataset_integrity_manifest.csv`, `phase2_readiness.json`, `phase3_readiness.json`, `phase4a_readiness.json`, etc.).
- **Phase 1 Inventory Verification (`wastepnoa_inventory.csv`, `15,071` rows):**
  - `valid_foreground_annotation`: `2,055`
  - `valid_background_only`: `13,016`
  - Disk cross-check (mapping `data/...` -> `../wastewatch_data/...`): `0` missing `.tif` images, `0` image file-size mismatches, `0` missing foreground `_color`/`_instanceIds`/`_labelIds` masks.

---

## 4. Dataset Path Validation & Required Path Changes

### 4.1 Current Path Resolution Check (`FAIL` inside `Wastewatch_AI/`)
All relative paths currently configured in `configs/dataset.yaml` and `configs/training/*.yaml` resolve against `Wastewatch_AI/` and **fail** because `Wastewatch_AI/data/` does not exist:

| Config Key | Configured Value | Resolves in `Wastewatch_AI/` | Resolves in `../wastewatch_data/` |
| :--- | :--- | :---: | :---: |
| `configs/dataset.yaml` -> `paths.root` | `data/raw/wastepnoa` | `False` | `True` (`../wastewatch_data/raw/wastepnoa`) |
| `configs/dataset.yaml` -> `paths.readme` | `data/raw/wastepnoa/README.txt` | `False` | `True` (`../wastewatch_data/raw/wastepnoa/README.txt`) |
| `configs/dataset.yaml` -> `paths.annotations_dir` | `data/raw/wastepnoa/annotations/annotations` | `False` | `True` (`../wastewatch_data/raw/wastepnoa/annotations/annotations`) |
| `configs/dataset.yaml` -> `paths.year_dirs.2018..2023` | `data/raw/wastepnoa/<year>/<year>` | `False` (`0/6`) | `True` (`6/6`: `../wastewatch_data/raw/wastepnoa/<year>/<year>`) |
| `configs/training/*.yaml` -> `experiment.splits.*` | `data/splits/spatial_*.csv` | `False` | `True` (`../wastewatch_data/splits/spatial_*.csv`) |

### 4.2 Critical Code Inspection Findings on Path Resolution
Inspecting `ml/scripts/train_segmentation.py`, `ml/datasets/torch_dataset.py`, `ml/datasets/image_mask_loader.py`, `ml/datasets/wastepnoa.py`, `ml/scripts/run_phase4a_smoke_test.py`, and `tests/test_phase0_env.py` revealed **three critical coupling points**:
1. **`train_segmentation.py` does not read `configs/dataset.yaml`:** It loads split manifests using `WORKSPACE_ROOT / exp_cfg["splits"]["train"]` (`configs/training/spatial_*.yaml`) and passes `WORKSPACE_ROOT` to `WastePNOATorchDataset`.
2. **Frozen CSVs bake in a leading `"data/"` prefix:** Every row in `../wastewatch_data/splits/*.csv`, `master_sample_manifest.parquet`, and `wastepnoa_inventory.csv` stores `image_path` as `"data/raw/wastepnoa/<year>/<year>/<file>.tif"` and `semantic_mask_path` as `"data/raw/wastepnoa/annotations/annotations/<file>_gtFine_labelIds.png"`. Because `../wastewatch_data/` contains `raw/`, `metadata/`, `splits/` directly (with no intermediate `data/` subfolder), even changing `workspace_root` to `../wastewatch_data` would incorrectly look for `../wastewatch_data/data/raw/...` unless the `"data/"` prefix is mapped or bridged.
3. **Tests assert `Wastewatch_AI/data/...` and relative paths:** `tests/test_phase0_env.py` asserts `data/raw/wastepnoa`, `data/raw/regulatory`, `data/interim`, `data/processed`, `data/metadata`, `data/splits` (plus `ml/inference`, `models/checkpoints`, `models/exported`, `reports`, `notebooks`, `backend`, `frontend`) exist inside `Wastewatch_AI/`, and `tests/test_phase4a_models.py` reads `"data/metadata/dataset_integrity_manifest.csv"` relative to `Wastewatch_AI/`.

### 4.3 Recommended Solutions (Awaiting User Approval — No Changes Made)

- **Option A — Directory Junctions Inside `Wastewatch_AI/data/` (Recommended, Zero Code/Config/Split Edits):**
  - Create `data/`, `data/interim/`, and `data/processed/` inside `Wastewatch_AI/`, and create Windows NTFS directory junctions (`mklink /J`) linking:
    - `data/raw` -> `../../wastewatch_data/raw`
    - `data/metadata` -> `../../wastewatch_data/metadata`
    - `data/splits` -> `../../wastewatch_data/splits`
  - Also create empty placeholder directories `ml/inference`, `models/checkpoints`, `models/exported`, `reports`, `notebooks`, `backend`, `frontend`.
  - **Advantages:** Zero data duplication; `configs/dataset.yaml`, `configs/project.yaml`, `configs/splits.yaml`, `configs/training/*.yaml`, frozen CSV `"data/..."` paths, `train_segmentation.py`, and `tests/test_phase0_env.py` all work unmodified; `.gitignore` already excludes `data/raw/`, `data/interim/`, `data/processed/`, `data/metadata/`, and `data/splits/`.

- **Option B — Explicit Relative Config Changes + Loader `"data/"` Prefix Remapping (No Junctions):**
  - Update `configs/dataset.yaml` `paths` keys to `../wastewatch_data/raw/wastepnoa...`:
    - `root: "../wastewatch_data/raw/wastepnoa"`
    - `readme: "../wastewatch_data/raw/wastepnoa/README.txt"`
    - `annotations_dir: "../wastewatch_data/raw/wastepnoa/annotations/annotations"`
    - `year_dirs.2018..2023: "../wastewatch_data/raw/wastepnoa/<year>/<year>"`
  - Also update `configs/project.yaml` (`data_raw`, `data_metadata`, `data_splits`, `regulatory_raw`), `configs/geospatial.yaml` (`local_regulatory_dir`), `configs/splits.yaml`, and `configs/training/*.yaml` (`splits.*`) to `../wastewatch_data/...`.
  - Update `ml/scripts/train_segmentation.py`, `ml/datasets/torch_dataset.py`, `ml/datasets/image_mask_loader.py`, `ml/datasets/wastepnoa.py`, and `ml/scripts/run_phase4a_smoke_test.py` to accept a configurable `data_root` (defaulting to `../wastewatch_data` or env var `WASTEWATCH_DATA_ROOT`) that strips/remaps a leading `"data/"` prefix from frozen CSV paths without altering the frozen CSVs.
  - **Trade-off:** Modifies `configs/*.yaml` (changing their SHA-256 checksums relative to `dataset_integrity_manifest.csv`) and requires updating `tests/test_phase0_env.py` and `tests/test_phase4a_models.py`.

---

## 5. Frozen Split & Integrity Manifest Verification

### 5.1 Frozen Split CSVs (`../wastewatch_data/splits/`)
All `10` frozen split files exist, match Phase 3 row counts, and have `0` missing image/mask references when mapped to `../wastewatch_data/`:

| Split File | Rows | Foreground | Background-Only | Missing File Refs | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `spatial_train.csv` | 9,768 | 1,430 | 8,338 | 0 | **PASS** |
| `spatial_validation.csv` | 2,240 | 321 | 1,919 | 0 | **PASS** |
| `spatial_test.csv` | 3,061 | 304 | 2,757 | 0 | **PASS** |
| `temporal_known_site_train.csv` | 5,297 | 770 | 4,527 | 0 | **PASS** |
| `temporal_known_site_validation.csv` | 976 | 109 | 867 | 0 | **PASS** |
| `temporal_known_site_test.csv` | 8,169 | 1,128 | 7,041 | 0 | **PASS** |
| `temporal_unseen_site_train.csv` | 4,298 | 637 | 3,661 | 0 | **PASS** |
| `temporal_unseen_site_validation.csv` | 985 | 152 | 833 | 0 | **PASS** |
| `temporal_unseen_site_test.csv` | 2,071 | 214 | 1,857 | 0 | **PASS** |
| `multitemporal_test_pairs.csv` | 747 pairs | — | — | 0 | **PASS** |

### 5.2 SHA-256 Checksum Audit (`dataset_integrity_manifest.csv`)
- **Data Artifacts (`11/11` — `master_sample_manifest.parquet` + all `10` split CSVs):** Exact size and SHA-256 match (**PASS**).
- **`requirements-audit.txt` (`1/1`):** Exact size (`544` bytes) and SHA-256 match (**PASS**).
- **Config YAML Files (`7/7` — `project.yaml`, `dataset.yaml`, `geospatial.yaml`, `splits.yaml`, `preprocessing.yaml`, `training_candidates.yaml`, `evaluation.yaml`):**
  - Raw byte SHA-256 fails on Windows checkout because Git (`core.autocrlf=true`) converted `LF` (`\n`) to `CRLF` (`\r\n`) (+21 to +48 bytes matching exact line counts).
  - Normalizing `CRLF -> LF` produces **`7/7` exact SHA-256 matches** (**PASS WITH CONDITIONS**). Note that `tests/test_phase4a_models.py::test_frozen_split_integrity_and_portability()` hashes `p.read_bytes()` directly and will fail on these 7 YAMLs unless LF endings are restored (e.g., via `.gitattributes` / `core.autocrlf=false`).

---

## 6. GPU Training Compatibility Assessment

Detected GPU: **`NVIDIA GeForce RTX 4060 Laptop GPU` (`8,188 MiB` total / `7,957 MiB` free VRAM, Ada Lovelace `sm_89`, Driver `560.94`, Max CUDA `12.6`)**.

| Assessment Parameter | SegFormer-B0 (`3,714,915` params) | U-Net ResNet34 (`24,436,659` params) |
| :--- | :--- | :--- |
| **Training Feasibility** | **PASS (Feasible)** | **PASS (Feasible)** |
| **Recommended Image Resolution** | **`512 x 512`** (native WastePNOA size; do not downsample due to small objects) | **`512 x 512`** (native WastePNOA size; do not downsample due to small objects) |
| **Mixed Precision (`amp: true`)** | **Supported & Required** (`torch.amp.autocast("cuda")` FP16 + `GradScaler` already wired in `SegmentationTrainer`) | **Supported & Required** (`torch.amp.autocast("cuda")` FP16 + `GradScaler` already wired in `SegmentationTrainer`) |
| **Recommended Batch Size** | **`8`** per existing `spatial_segformer.yaml` (fallback to **`4`** if peak attention VRAM approaches WDDM limit) | **`8`** per existing `spatial_unet.yaml` (fits comfortably under FP16 AMP) |
| **Gradient Accumulation** | **Recommended (`grad_accum_steps: 2` for `batch_size=8`, or `4` for `batch_size=4`)** -> maintains `effective_batch_size = 16` | **Recommended (`grad_accum_steps: 2` for `batch_size=8`)** -> maintains `effective_batch_size = 16` |
| **DataLoader `num_workers`** | **`2` to `4`** (`4` is configured; monitor RAM since Windows `spawn` workers duplicate imports across `9.57 GiB` free RAM) | **`2` to `4`** (`4` is configured; `num_workers: 2` safer if browser/IDE remain open) |

### Expected Memory & Platform Caveats
1. **WDDM VRAM Ceiling (`7,957 MiB` free):** Windows WDDM reserves `~231 MiB` for display composition and silently spills allocations exceeding dedicated VRAM into slower shared system memory over PCIe rather than raising OOM cleanly. Under FP16 AMP (`512x512`, `batch_size=8`), SegFormer-B0's high-resolution stage-1 self-attention (`128x128` tokens) is the primary activation-memory peak; if `nvidia-smi` shows near-full VRAM during the planned 2-step GPU smoke test, drop `batch_size` to `4` and raise `grad_accum_steps` to `4`.
2. **Laptop Power Cap (`35.00 W` observed in `P3`):** `nvidia-smi -q` showed `Current Power Limit: 35.00 W` (`Default: 55.00 W`, `Max: 140.00 W`) and `SW Power Cap: Active`. Plug in AC power and select Balanced/Performance thermal mode before full training.
3. **Windows `DataLoader` (`spawn`):** `ml/scripts/train_segmentation.py` creates `DataLoader(..., num_workers=4)` without `pin_memory=True` or `persistent_workers=True`; verify `num_workers=4` under Windows `spawn` during the GPU smoke test (`WastePNOATorchDataset` is picklable).

---

## 7. Project Integrity & Lightweight Verification Checks

- **Cloned Source Structure:** Present and intact across `configs/` (`12` YAMLs), `ml/` (`23` `.py` files), `geospatial/` (`9` `.py` files), `tests/` (`7` `.py` files), `docs/` (`23` `.md` files), `README.md`, `.env.example`, `.gitignore`, `requirements-audit.txt`, `requirements-ml.txt`, `requirements-ml-cpu.txt`.
- **Missing Empty/Gitignored Directories:** `13` directories checked by `tests/test_phase0_env.py::test_required_directories_exist` do not exist post-clone (`data/raw/wastepnoa`, `data/raw/regulatory`, `data/interim`, `data/processed`, `data/metadata`, `data/splits`, `ml/inference`, `models/checkpoints`, `models/exported`, `reports`, `notebooks`, `backend`, `frontend`).
- **Lightweight Checks Executed (Read-Only, `.venv/Scripts/python.exe`):**
  - `ml/scripts/audit_training_hardware.py`: **PASS** (exit code `0`; confirmed `Python 3.12.10`, `20` logical CPUs, `135.26 GiB` free disk, `RTX 4060 Laptop GPU`, `8188 MiB`, driver `560.94`, `torch_installed: false`).
  - Python AST syntax check across all `42` repository `.py` files: **PASS** (`0` syntax errors).
  - `pytest` suite (`tests/`): **NOT RUN / BLOCKED** until `.venv` dependencies (`requirements-audit.txt`, `requirements-ml.txt`, CUDA PyTorch) are installed (`pytest` is absent from `.venv`, and `test_phase0_env.py` requires `.venv`).

---

## 8. Dependency Installation Recommendations (Await User Approval)

Do **not** install `requirements-ml-cpu.txt` (`+cpu` wheels) on this laptop. Once approved:

1. **Activate `.venv` (`Python 3.12.10`):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install CUDA-Enabled PyTorch & Torchvision (Matching Driver CUDA <= `12.6` and Phase 4A Target Version `2.15.0` / `0.29.2` if available on the PyTorch CUDA index; otherwise latest compatible `cu126`/`cu124` release):**
   - Driver `560.94` supports up to **CUDA 12.6** (`cu126` or `cu124` wheels are compatible; avoid `cu128+` wheels unless updating the NVIDIA driver first).
   - Install from the official PyTorch CUDA wheel index (`https://download.pytorch.org/whl/cu126` or `https://download.pytorch.org/whl/cu124`), e.g.:
     ```powershell
     .\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu126
     ```
     *(If `2.15.0` is not published under `cu126`, check `cu124` or install the matching CUDA-12.6-compatible `torch`/`torchvision` release before `requirements-ml.txt`.)*
3. **Install Portable ML & Audit Requirements:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
   ```
4. **Verify Installation & CUDA Before Running Tests or Smoke Checks:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip check
   .\.venv\Scripts\python.exe ml\scripts\audit_training_hardware.py
   ```
   Confirm `"torch_installed": true`, `"cuda_available": true`, and `"NVIDIA GeForce RTX 4060 Laptop GPU"` in `gpu_devices`.

---

## 9. Identified Errors, Gaps, and Blockers

1. **BLOCKER — Empty `.venv` (Missing PyTorch CUDA & ML/Audit Stack):** `.venv/` currently contains only `pip 26.3`; `torch`, `torchvision`, `transformers`, `segmentation-models-pytorch`, `rasterio`, and `pytest` are not installed.
2. **BLOCKER — External Dataset Path Mismatch (`../wastewatch_data/` vs `data/`):** `Wastewatch_AI/data/` is missing while the dataset sits in sibling `../wastewatch_data/`, and frozen CSVs embed the `"data/..."` prefix. Requires user approval for either **Option A** (NTFS junctions under `Wastewatch_AI/data/`) or **Option B** (config + loader `"data/"` prefix remapping).
3. **FAILURE IN TESTS — Missing Empty Placeholder Directories:** `tests/test_phase0_env.py` expects `ml/inference`, `models/checkpoints`, `models/exported`, `reports`, `notebooks`, `backend`, `frontend`, plus the `data/*` directories.
4. **CHECKSUM MISMATCH — CRLF Line Endings on 7 YAML Configs:** Git checkout (`core.autocrlf=true`) converted `LF` -> `CRLF` on `configs/*.yaml`, breaking raw `SHA-256` verification in `tests/test_phase4a_models.py::test_frozen_split_integrity_and_portability()`.
5. **CONDITION — Power Mode & Shell PATH:** Default `PATH` resolves `Python 3.11.9` instead of `.venv` (`Python 3.12.10`), and GPU idle `nvidia-smi` reports `35.00 W` current power cap.
6. **KNOWN SCOPE GAP — Empty `regulatory/` Folder:** `../wastewatch_data/raw/regulatory/` has `0` files (expected from Phase 2/3; does not block Phase 4B segmentation training).

---

## 10. Overall Readiness Verdict & Recommended Next Steps (Stop & Await Approval)

- **Overall Readiness Verdict:** **PASS WITH CONDITIONS** (Hardware and dataset files are intact and GPU-capable; blocked from immediate training solely by unpopulated `.venv` dependencies and sibling dataset path wiring).
- **Next Actions Requiring Explicit User Approval:**
  1. Approve dataset path strategy (**Option A: NTFS junctions under `data/`** vs **Option B: config edits + loader `"data/"` prefix remapping**), plus creation of empty repo directories and restoring `LF` endings on `configs/*.yaml`.
  2. Approve installing CUDA PyTorch (`cu126`/`cu124`) + `requirements-ml.txt` into `.venv/`.
  3. After approval & setup: run `pytest -v`, verify `torch.cuda.is_available() == True`, and execute a bounded 2-step `512x512` GPU memory smoke test before any full Phase 4B training.
