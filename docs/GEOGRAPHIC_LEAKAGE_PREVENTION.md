# Geographic Leakage Prevention

## Leakage Sources Identified in Phase 2
1. **Within-Year Tile Overlaps:** `4,836` same-year overlapping footprint pairs exist across WastePNOA tiles.
2. **Cross-Year Tile Overlaps:** `18,838` cross-year overlapping footprint pairs exist (`15,431` with non-matching filename keys).
3. **Geographically Dispersed Landfill IDs:** `landfill_id=16` (`34.43 km`) and `landfill_id=20` (`37.22 km`) span multiple distinct physical clusters.
4. **Exact Duplicate Tiles:** `2` within-year duplicate pairs (`4` rows) in `landfill_id=4` (`2018` and `2021` `tile_0025` / `tile_0026`).

## Conservative Grouping Policy
- `physical_site_id` (`SITE_0001`–`SITE_0136`) groups overlapping or nearby (`<= 1500 m`) footprints.
- `leakage_group_id` (`LKG_0001`–`LKG_0126`) takes the connected components of `physical_site_id`, footprint overlaps, and original `landfill_id`.
- **Rule for Phase 3 Splits:** All observations sharing a `leakage_group_id` must be assigned to the exact same train, validation, or test split. Within-year duplicate pairs must be deduplicated before training.
