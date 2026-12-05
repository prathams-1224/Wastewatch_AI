# Temporal Analysis Protocol

## Core Definitions
1. **Same Landfill ID != Same Physical Site:** `landfill_id` is an initial dataset grouping hint, not an authoritative facility boundary.
2. **Same Filename Key != Exact Geographic Overlap:** Out of `5,767` matching `(landfill_id, polygon_id, tile_id)` keys across 2018–2023, `2,857` are `exact_grid_aligned`, `537` are `partial_overlap`, and `2,373` are `geographically_inconsistent`.
3. **Exact Grid Alignment != Pixel-Level Registration:** Even `exact_grid_aligned` pairs exhibit a median residual displacement of `2.536 px` (`0.766 m`) due to orthorectification differences.

## Common Valid Pixel & Resampling Rules
- Always intersect validity masks (`valid_a & valid_b`), excluding `alpha == 0`, `nodata`, and non-finite pixels in either acquisition.
- When resampling is required, use continuous interpolation (`bilinear`) for RGB imagery and `nearest` for semantic masks to preserve exact class IDs `{0, 1, 2}`.
- Never compare non-overlapping regions or infer physical waste removal from visual disappearance alone (waste may be covered, obscured, or differently annotated).

## Change Conservation Identities
All reference and predicted change metrics must satisfy:
- `earlier_area = persistent_area + removed_area`
- `later_area = persistent_area + new_area`
- `net_change = new_area - removed_area`
