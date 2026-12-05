# Regulatory Data Feasibility

## Investigated Official Sources
1. **MITECO Landfill GIS (`Vertederos de Residuos`, 1:25,000):** Official landing page accessible (`miteco.gob.es`), but the download endpoint (`gis.miteco.gob.es/descargas/app/DescargaFichero?f=vertederos-residuos.zip`) serves an interactive HTML form rather than a direct machine-readable ZIP.
2. **MITECO RPGR (`Registro de Producción y Gestión de Residuos`):** Interactive Sede Electrónica query portal with per-query limits; no bulk geospatial export.
3. **ECJ Landfill Compliance Case (`Case C-454/14` / `OJ C 145`):** Historical legal text baseline; no GIS coordinates.
4. **Autonomous Community Registries:** Fragmented across 17 regional portals with heterogeneous schemas and limited centralized enforcement GIS.

## Matching Pilot Outcome & Scientific Guardrail
- Across `10` representative WastePNOA sites, `10 / 10` are assigned `unresolved` because no machine-readable official facility GIS dataset was automatically retrievable.
- **Guardrail:** Absence from an inventory does not imply illegality, and a regulatory violation does not prove all visible waste on a property is illegally dumped. Visual waste detection and legal status remain strictly separated.
