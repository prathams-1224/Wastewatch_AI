# WasteWatch AI

**AI-Based Illegal Waste Dump Site Detection Using Historical Multitemporal Remote Sensing Imagery**

## Overview

WasteWatch AI is an academic AI/ML and geospatial engineering project focused on Spain across the historical study period **2018–2023**. Its objective is to develop a semantic segmentation system that detects visible waste accumulations and leachate ponds in high-resolution historical aerial imagery, geographically localizes those detections, and analyzes historical waste-area changes across multiple observations of the same physical sites.

Separately from visual detection, independent Spanish regulatory evidence is used to investigate whether detected waste sites may be unauthorized.

> **Important Scope Boundary:** WasteWatch AI is strictly a historical multitemporal analysis system. Real-time imagery acquisition and real-time monitoring are explicitly out of scope.

## Primary Dataset

- **Dataset:** WastePNOA (obtained through authorized researcher-provided access)
- **Official Information:** https://m4d.iti.gr/wastepnoa-dataset/
- **Official Paper:** https://www.mdpi.com/2072-4292/18/22/4003
- **Official Code Repository:** https://github.com/GeorgeTsio/WastePNOA

### Semantic Class IDs

| Class ID | Label |
| :--- | :--- |
| `0` | Background |
| `1` | Leachate pond |
| `2` | Waste pile |

## Current Project Status

- **Current Phase:** Phase 0 — Clean Project Initialization Only.
- **Full Historical Footprint Audit:** Not yet completed (scheduled for Phase 1).
- Do not assume that repeated landfill identifiers in filenames represent identical geographic regions until raster footprints are audited.

## Repository Layout

- `configs/` — Project and dataset YAML configurations ([project.yaml](file:///C:/Users/Lenovo/OneDrive/Desktop/Wastewatch_AI/configs/project.yaml), [dataset.yaml](file:///C:/Users/Lenovo/OneDrive/Desktop/Wastewatch_AI/configs/dataset.yaml))
- `data/` — Local raw, interim, processed, metadata, and split storage (gitignored)
- `docs/` — Project scope, roadmap, environment setup, dataset registry, scientific requirements, and phase reports
- `geospatial/` — Spatial indexing, mosaicking, registration, temporal alignment, and regulatory evidence modules
- `ml/` — Datasets, preprocessing, models, training, evaluation, inference, and scripts
- `tests/` — Automated verification tests
- `backend/` & `frontend/` — Reserved for future FastAPI/PostGIS and Next.js/MapLibre application phases
