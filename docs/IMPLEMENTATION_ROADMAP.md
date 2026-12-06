# Implementation Roadmap

## Phase 0: Clean Project Initialization (Completed)
- Validate workspace isolation and WastePNOA directory layout.
- Audit system hardware, OS, Python, Git, Node.js, and GPU/CUDA availability.
- Create clean modular directory structure.
- Set up isolated `.venv` with dataset/geospatial audit dependencies only.
- Author `configs/project.yaml`, `configs/dataset.yaml`, `.env.example`, `.gitignore`, and core documentation.
- Initialize local Git repository and run Phase 0 environment verification tests.

## Phase 1: Full Dataset & Geospatial Footprint Audit (Completed)
- Audit all TIFFs across 2018–2023 (dimensions, channels, dtype, CRS, affine transforms, pixel spacing, nodata, corruption).
- Verify completeness of the shared `annotations/` archive and image-to-annotation matching before applying the background-only rule.
- Extract actual raster footprints, compute spatial overlaps, and verify whether repeated `landfill_<id>` / `polygon_<id>` / `tile_<id>` identifiers share physical coordinates.
- Generate dataset metadata tables in `data/metadata/`.

## Phase 2–3: Leakage-Free Splits & Preprocessing (Completed)
- Construct geographically independent spatial splits using verified physical footprints.
- Construct temporal generalization splits across 2018–2023.
- Build PyTorch datasets and preprocessing pipelines.

## Phase 4A–4C: Model Training & Validation (In Progress — SegFormer-B0 & U-Net ResNet34 Spatial Training Completed)
- Phase 4A: SegFormer-B0 and U-Net ResNet34 implementation and CPU smoke tests (`Completed`).
- Phase 4B: GPU laptop readiness audit (`RTX 4060 Laptop GPU`, CUDA `12.6`) and `512x512` real-data GPU smoke tests (`Completed`).
- Phase 4C.1–4C.2: Pretrained weight acquisition (`nvidia/mit-b0`, `smp-hub/resnet34.imagenet`) and GPU/DataLoader benchmarking (`Completed`).
- Phase 4C.3: SegFormer-B0 1-epoch pilot and full spatial GPU training (`Completed` — best `val_foreground_miou = 0.538772` at Epoch 10).
- Phase 4C.4: U-Net ResNet34 1-epoch pilot and full spatial GPU training (`Completed` — best `val_foreground_miou = 0.480057` at Epoch 2).
- Next: Held-out model comparison on `spatial_test.csv` and temporal generalization benchmarks.

## Phase 4: Multitemporal Change Analysis & Regulatory Cross-Referencing (Planned)
- Perform geographically aligned multitemporal waste-area change analysis in a projected metric CRS.
- Integrate independent Spanish regulatory evidence to investigate potentially unauthorized sites.

## Phase 5: Interactive Geospatial Web Application (Planned)
- Initialize FastAPI + PostgreSQL/PostGIS backend and Next.js + MapLibre GL JS frontend.
