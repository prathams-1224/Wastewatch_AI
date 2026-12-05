# Dataset Registry

## Primary Dataset: WastePNOA

- **Access Status:** Obtained through authorized researcher-provided access.
- **License & Redistribution:** Restricted academic/research dataset. Raw imagery, annotations, and archives are excluded from Git via `.gitignore` and must not be redistributed or uploaded to third-party services without explicit permission.
- **Official Information:** https://m4d.iti.gr/wastepnoa-dataset/
- **Official Paper:** https://www.mdpi.com/2072-4292/18/22/4003
- **Official Code Repository:** https://github.com/GeorgeTsio/WastePNOA

## Local Relative Paths (Verified in Phase 0)

All raw dataset files are stored locally under `data/raw/wastepnoa/` without duplication:

| Component | Relative Path | Status |
| :--- | :--- | :--- |
| Official README | `data/raw/wastepnoa/README.txt` | Present (extracted) |
| 2018 Imagery | `data/raw/wastepnoa/2018/2018` | Present (extracted `.tif` files) |
| 2019 Imagery | `data/raw/wastepnoa/2019/2019` | Present (extracted `.tif` files) |
| 2020 Imagery | `data/raw/wastepnoa/2020/2020` | Present (extracted `.tif` files) |
| 2021 Imagery | `data/raw/wastepnoa/2021/2021` | Present (extracted `.tif` files) |
| 2022 Imagery | `data/raw/wastepnoa/2022/2022` | Present (extracted `.tif` files) |
| 2023 Imagery | `data/raw/wastepnoa/2023/2023` | Present (extracted `.tif` files) |
| Shared Annotations | `data/raw/wastepnoa/annotations/annotations` | Present (extracted `.png` files) |

## Format & Annotation Policy

- **Image Filename Convention:** `<year>_landfill_<landfill_id>_polygon_<polygon_id>_tile_<tile_id>.tif`
- **Semantic Mask Suffix:** `_gtFine_labelIds.png` (alongside `_gtFine_color.png` and `_gtFine_instanceIds.png`)
- **Semantic Class IDs:**
  - `0` = Background
  - `1` = Leachate pond
  - `2` = Waste pile
- **Background-Only Rule:** Per `README.txt`, patches without foreground annotation files in `annotations/` are background-only samples. This rule will only be applied in Phase 1 after verifying annotation archive completeness and image-to-annotation matching.
- **Sample Inspection & Phase 1 Audit Summary:** All 15,071 TIFFs (2018–2023) are verified `512 x 512`, 4-band RGBA, `uint8`, `EPSG:4326`, with zero corrupt images and 2,055 complete foreground annotation triplets (13,016 background-only). Physical ground pixel spacing varies (`0.189 m`–`0.422 m`).
- **Historical Footprint Audit Status:** Completed in Phase 1 (`data/metadata/image_footprints.geojson`, `data/metadata/landfill_site_inventory.csv`, `data/metadata/temporal_candidates.csv`). Two `landfill_id`s (`16` and `20`) span >34 km and must not be treated as single contiguous sites; spatial splits must use verified raster footprints.
