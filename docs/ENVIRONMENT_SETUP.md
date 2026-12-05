# Environment Setup

## Python Virtual Environment

Phase 0 uses an isolated local virtual environment at `.venv/` created with Python 3.12.

### Create Environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-audit.txt
```

### Verify Environment
```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v
```

## Phase 0 Dependency Scope

Only lightweight dataset and geospatial auditing dependencies are installed in Phase 0 (`numpy`, `pandas`, `Pillow`, `rasterio`, `shapely`, `pyproj`, `pyarrow`, `opencv-python-headless`, `matplotlib`, `scipy`, `ImageHash`, `PyYAML`, `tqdm`, `pytest`).

Large training frameworks (PyTorch, Torchvision, Transformers, CUDA toolkits) and web frameworks (FastAPI, Next.js) are intentionally deferred to later phases.
