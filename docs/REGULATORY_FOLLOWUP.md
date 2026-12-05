# Regulatory Feasibility Follow-Up

## 1. MITECO WMS Catalogue (`d6a2127c-8ae7-407a-ab5a-2f4a6be8da98`)
- **WMS Endpoint Probed:** `https://wms.mapama.gob.es/sig/EvaluacionAmbiental/Residuos/Vertederos`
- **Observed Response:** Endpoint is live over HTTPS (verified with `certifi` CA bundle), returning `<ServiceExceptionReport version="1.1.1">` (`InvalidFormat` / ArcGIS Server 10.8 `NullReferenceException` in `ConstruirServiceArcGISBaseUrl()`).
- **Vector ZIP Endpoint:** `https://gis.miteco.gob.es/descargas/app/DescargaFichero?f=vertederos-residuos.zip` returns an interactive HTML download form (3,403 bytes) requiring manual browser interaction.
- **Manual Download Instructions (for User):** Open `https://www.miteco.gob.es/es/cartografia-y-sig/ide/descargas/calidad-y-evaluacion-ambiental/vertederos-residuos.html` in a browser, accept terms/complete any form prompt, and place the extracted Shapefile in `data/raw/regulatory/vertederos-residuos/`.

## 2. EU Court of Justice Sources (`Case C-454/14`)
- **Judgment (`25 February 2016`, Directive `1999/31/EC` Art. 14):** Establishes historical non-compliance/closure failures for listed municipal and industrial landfills across Spanish Autonomous Communities.
- **Limitation:** Legal texts list site/municipality names without machine-readable GIS coordinates or WastePNOA-era (2018–2023) authorization histories.

## 3. Conclusion on Independent Illegal-Dumping Evaluation
- Automated retrieval of machine-readable historical authorization and enforcement GIS records is **not feasible without manual regulatory dataset acquisition/curation**.
- Visual waste segmentation and change detection can proceed in Phase 4+, while legal illegality classification remains strictly deferred pending verified regulatory records.
