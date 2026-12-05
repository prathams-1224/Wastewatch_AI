# Registration Uncertainty Policy

## Findings from Phase 2 & Phase 3
- Even `exact_grid_aligned` pairs exhibit residual orthorectification displacement (Phase 2 pilot median: `2.536 px` / `0.766 m`).
- Registration quality tiers in `data/splits/multitemporal_test_pairs.csv`:
  - **Tier A (`8` pairs):** Grid-aligned and independently verified reliable (`displacement_px <= 4.0`). Preferred for pixel-level change evaluation.
  - **Tier B (`600` pairs):** Grid-aligned, registration unverified. Suitable for area-level change analysis with uncertainty disclosure.
  - **Tier C (`139` pairs):** Partial overlap or uncertain/failed registration. Excluded from high-confidence pixel-level change evaluation.

## Sensitivity & Reporting Protocol
- Evaluate boundary uncertainty bands of `1`, `3`, and `5` pixels (converted to metres per image using `horizontal_pixel_spacing_m` and `vertical_pixel_spacing_m`).
- Report both **unbuffered reference change** and **registration-tolerant change** measurements in Phase 4+, without warping imagery on unreliable feature matches or hiding model errors.
