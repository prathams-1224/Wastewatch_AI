# Annotation Conflict Policy

## Overlap & Conflict Types
1. **Duplicate Spatial Coverage:** Identical within-year tiles (`landfill_id=4`, `tile_0025/0026`) — deduplicated in `master_sample_manifest.parquet`.
2. **Genuine Semantic Disagreement in Overlapping Tiles:** Observed in Phase 2 pilot mosaics (`SITE_0013`: `32,409` conflicting pixels in 2020 and `1,187` in 2023; `SITE_0056`: `1,332` in 2020).
3. **Invalid/Transparent Overlap Regions:** Handled via `alpha > 0` validity masks and ignore label `255`.

## Policy
- **Segmentation Splits:** Keep all overlapping tiles in the same `leakage_group_id` so no overlap crosses train/validation/test boundaries.
- **Site-Level Mosaics & Area Statistics:** Use deterministic tile ownership (`sorted(tile_id)`) so overlapping pixels are never double-counted, and flag conflicting overlap pixels as uncertain rather than silently overwriting incompatible labels.
