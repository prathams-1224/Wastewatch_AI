# Project Scope

## Project Title
**WasteWatch AI**: AI-Based Illegal Waste Dump Site Detection Using Historical Multitemporal Remote Sensing Imagery

## Objective
1. Detect visible waste accumulations (`Waste pile`) and `Leachate pond` features using high-resolution historical aerial imagery from Spain.
2. Geographically localize detections using raster georeferencing metadata.
3. Analyze historical waste-area changes across multiple observations of the same geographical areas (2018–2023).
4. Separately cross-reference detections with independent Spanish regulatory evidence to investigate potentially unauthorized waste disposal.

## Included Scope
- **Study Region:** Spain.
- **Historical Study Period:** 2018–2023.
- **Primary Dataset:** WastePNOA (authorized researcher-provided access).
- **Task Formulation:** Three-class semantic segmentation (`0 = Background`, `1 = Leachate pond`, `2 = Waste pile`).
- **Evaluation Protocols:**
  - Geographically independent spatial generalization evaluation.
  - Temporal generalization evaluation across unseen years.
  - Geographically aligned multitemporal waste-area change analysis.
- **Future Application:** Interactive geospatial web application (FastAPI + PostGIS backend; Next.js + MapLibre GL JS frontend).

## Excluded Scope
- No real-time imagery acquisition or live satellite/aerial monitoring.
- No inference of illegality from visual appearance alone—Spanish regulatory evidence must be investigated separately before making unauthorized dumping claims.
- No redistribution or public upload of restricted WastePNOA imagery or annotations.

## Distinction Between Core Experiments

The following three experiments address distinct scientific questions and **must never be treated as interchangeable**:

1. **Spatial Generalization Evaluation:** Measures how well the segmentation model generalizes to geographically unseen physical sites. Overlapping patches or repeated observations of the same physical site must not leak between train and test splits.
2. **Temporal Generalization Evaluation:** Measures how well a model trained on historical years generalizes to unseen acquisition years (e.g., testing on a held-out year).
3. **Geographically Aligned Multitemporal Change Detection:** Measures physical waste-area changes over time at the *same* geographical location. Requires verifying exact spatial overlap via raster footprints (not filename matching alone) and computing areas in an appropriate projected metric CRS (never in square degrees).

> **Note:** The full historical footprint audit has not been completed in Phase 0. Do not claim that all repeated landfill identifiers represent identical geographic regions.
