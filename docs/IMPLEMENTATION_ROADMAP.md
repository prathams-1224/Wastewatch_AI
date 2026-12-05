# Implementation Roadmap

## Phase 0: Clean Project Initialization (Current)
- Validate workspace isolation and WastePNOA directory layout.
- Audit system hardware, OS, Python, Git, Node.js, and GPU/CUDA availability.
- Create clean modular directory structure.
- Set up isolated `.venv` with dataset/geospatial audit dependencies only.
- Author `configs/project.yaml`, `configs/dataset.yaml`, `.env.example`, `.gitignore`, and core documentation.
- Initialize local Git repository and run Phase 0 environment verification tests.

## Phase 1: Full Dataset & Geospatial Footprint Audit (Planned)
- Audit all TIFFs across 2018–2023 (dimensions, channels, dtype, CRS, affine transforms, pixel spacing, nodata, corruption).
- Verify completeness of the shared `annotations/` archive and image-to-annotation matching before applying the background-only rule.
- Extract actual raster footprints, compute spatial overlaps, and verify whether repeated `landfill_<id>` / `polygon_<id>` / `tile_<id>` identifiers share physical coordinates.
- Generate dataset metadata tables in `data/metadata/`.

## Phase 2: Leakage-Free Splits & Preprocessing (Planned)
- Construct geographically independent spatial splits using verified physical footprints.
- Construct temporal generalization splits across 2018–2023.
- Build PyTorch datasets and preprocessing pipelines.

## Phase 3: Model Training & Evaluation (Planned)
- Train and evaluate baseline and modern semantic segmentation architectures (U-Net with ResNet34 encoder, SegFormer).
- Run separate spatial generalization and temporal generalization benchmarks.

## Phase 4: Multitemporal Change Analysis & Regulatory Cross-Referencing (Planned)
- Perform geographically aligned multitemporal waste-area change analysis in a projected metric CRS.
- Integrate independent Spanish regulatory evidence to investigate potentially unauthorized sites.

## Phase 5: Interactive Geospatial Web Application (Planned)
- Initialize FastAPI + PostgreSQL/PostGIS backend and Next.js + MapLibre GL JS frontend.
