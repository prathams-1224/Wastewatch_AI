# Scientific Requirements

WasteWatch AI adheres to strict remote sensing, machine learning, and legal/ethical standards:

1. **Waste Presence vs. Legal Status:** Do not assume that all detected landfill or waste sites are illegal. Waste presence and legal authorization are separate concepts. Illegality must never be inferred solely from image appearance; independent Spanish regulatory evidence must be investigated first.
2. **Spatial Correspondence Verification:** Do not assume matching tile filenames or repeated landfill identifiers establish exact geographic overlap. Use actual raster footprints and georeferencing metadata to verify temporal correspondence.
3. **Resolution & CRS Integrity:** Do not assume a TIFF's pixel spacing equals its original sensor resolution, and do not hardcode a fixed physical ground resolution across all images.
4. **Metric Area Calculation:** Never calculate physical area directly using square degrees (e.g., EPSG:4326). Always project footprints or masks to an appropriate metric coordinate reference system before computing area.
5. **Zero Data Leakage:** Do not allow overlapping patches or repeated observations of the same physical site to leak into independent geographic test splits.
6. **No Fabrication:** Never fabricate annotations, acquisition dates, regulatory evidence, or model results.
7. **Experiment Separation:** Spatial generalization evaluation, temporal generalization evaluation, and geographically aligned multitemporal change detection are distinct experiments and must not be conflated.
8. **Data Governance:** Respect all WastePNOA license and access restrictions. Never store credentials in source code or Git, and never redistribute restricted imagery or annotations.
