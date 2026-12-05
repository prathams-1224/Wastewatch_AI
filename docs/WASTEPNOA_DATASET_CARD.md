# WastePNOA Dataset Card (2018–2023 Subset)

## Dataset Summary
- **Name:** WastePNOA (Spanish PNOA VHR Aerial Imagery for Waste Disposal Site Detection)
- **Official Information:** https://m4d.iti.gr/wastepnoa-dataset/
- **Official Paper:** Tsionkis et al., *"WastePNOA: A Dataset for Waste Disposal Site Detection Using PNOA Imagery"*, MDPI *Remote Sensing* (2026), https://www.mdpi.com/2072-4292/18/22/4003
- **Official Repository:** https://github.com/GeorgeTsio/WastePNOA
- **Local Scope:** 2018–2023 historical subset (15,071 TIFF images; 2,055 foreground-annotated; 13,016 background-only).
- **Full Official Dataset:** 2013–2023 (24,884 images across 132 landfill areas).

## Semantic Classes
| Class ID | Name | Valid Pixels (2018–2023) | % of Valid Pixels |
| :--- | :--- | ---: | ---: |
| `0` | Background | 3,904,764,091 | 98.8651% |
| `1` | Leachate pond | 21,615,902 | 0.5473% |
| `2` | Waste pile | 23,206,231 | 0.5876% |

- **Excluded Invalid/Transparent Pixels (`alpha == 0`):** 1,186,000 pixels across 24 images (excluded from valid class denominators).

## Technical Specifications (Verified across all 15,071 TIFFs)
- **Dimensions:** `512 x 512` (100% of files)
- **Bands & Color:** 4-band RGBA (`uint8`) (100% of files)
- **CRS:** `EPSG:4326` (100% of files)
- **Physical Pixel Spacing (Geodesic at patch center):**
  - Horizontal (`X`): min `0.189 m`, median `0.254 m`, mean `0.263 m`, max `0.419 m`
  - Vertical (`Y`): min `0.199 m`, median `0.259 m`, mean `0.267 m`, max `0.422 m`
  - Note: Output raster pixel spacing varies by latitude and PNOA orthophoto product; it does not necessarily equal original sensor GSD.

## Benchmark Reproduction & Access Policy
- **Benchmark Reproduction:** The official `WastePNOA-Spatial` and `WastePNOA-Temporal` benchmarks span 2013–2023. Because this project restricts the study period to 2018–2023, any experiments here are custom 2018–2023 subset evaluations and must not be presented as exact reproductions of the full 2013–2023 official benchmark.
- **Access & Cloud Training:** Obtained via authorized researcher-provided access. Although the published paper cites CC BY 4.0, third-party cloud GPU training permission for this local authorized archive is recorded as **UNVERIFIED**; raw imagery and annotations remain local and excluded from Git.
