"""Official Spanish & EU regulatory data source registry and bounded retrieval."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd


def build_regulatory_source_registry() -> list[dict[str, Any]]:
    """Return structured metadata for official Spanish and EU regulatory waste/landfill sources."""
    return [
        {
            "source_id": "MITECO_LANDFILL_GIS",
            "organization": "MITECO (Ministerio para la Transición Ecológica y el Reto Demográfico)",
            "official_url": "https://www.miteco.gob.es/es/cartografia-y-sig/ide/descargas/calidad-y-evaluacion-ambiental/vertederos-residuos.html",
            "dataset_title": "Vertederos de Residuos (Cartografía Digital 1:25.000)",
            "access_method": "Direct Shapefile ZIP download / WMS / INSPIRE ATOM",
            "geographic_coverage": "Spain (National: Peninsula, Balearics, Canary Islands, Ceuta, Melilla)",
            "temporal_coverage": "Compiled inventory snapshot (RPGR/PRTR/Autonomous Communities)",
            "publication_or_update_date": "Periodic updates (not a full historical time-series)",
            "available_identifiers": "Facility/Landfill codes (subject to shapefile schema)",
            "coordinate_or_geometry_availability": "Yes (ETRS89 Shapefile geometries)",
            "permit_info_availability": "Partial (authorized/controlled landfill registry)",
            "enforcement_info_availability": "No",
            "download_size": "3,403 bytes HTML form (ZIP requires interactive portal)",
            "license_and_usage": "MITECO / Spanish public sector spatial data reuse terms (attribution required)",
            "accessibility_status": "landing_page_accessible_zip_requires_interactive_portal",
        },
        {
            "source_id": "MITECO_RPGR",
            "organization": "MITECO",
            "official_url": "https://www.miteco.gob.es/es/calidad-y-evaluacion-ambiental/temas/prevencion-y-gestion-residuos/registro-produccion-y-gestion-residuos.html",
            "dataset_title": "Registro de Producción y Gestión de Residuos (RPGR)",
            "access_method": "Web portal / Sede Electrónica query interface (record limits per query)",
            "geographic_coverage": "Spain (National, fed by Autonomous Communities)",
            "temporal_coverage": "Active and historical facility registrations (date coverage varies by region)",
            "publication_or_update_date": "Continuous administrative updates",
            "available_identifiers": "NIMA, authorization codes, operator tax/facility IDs",
            "coordinate_or_geometry_availability": "Partial (municipality/address; coordinates not bulk-exported)",
            "permit_info_availability": "Yes (waste management authorization status)",
            "enforcement_info_availability": "No",
            "download_size": "N/A (interactive portal)",
            "license_and_usage": "Public administrative registry; no bulk scraping",
            "accessibility_status": "portal_interactive_only",
        },
        {
            "source_id": "ECJ_SPAIN_LANDFILL_CASE",
            "organization": "Court of Justice of the European Union (EUR-Lex)",
            "official_url": "https://eur-lex.europa.eu/legal-content/EN/TXT/?toc=OJ%3AC%3A2016%3A145%3AFULL&uri=uriserv%3AOJ.C_.2016.145.01.0010.01.ENG",
            "dataset_title": "EU Infringement Proceedings / CJEU Case Law on Uncontrolled Landfills in Spain (e.g. Case C-454/14, OJ C 145)",
            "access_method": "EUR-Lex HTML/PDF legal text",
            "geographic_coverage": "Spain (selected non-compliant/uncontrolled landfills listed in proceedings)",
            "temporal_coverage": "Pre-2016 infringement period (historical legal baseline)",
            "publication_or_update_date": "2016-04-25 (OJ C 145)",
            "available_identifiers": "Case numbers, municipality/site names in legal annexes",
            "coordinate_or_geometry_availability": "No (text/legal document only)",
            "permit_info_availability": "No",
            "enforcement_info_availability": "Yes (EU Directive 1999/31/EC & 2008/98/EC noncompliance)",
            "download_size": "Small HTML/PDF",
            "license_and_usage": "EUR-Lex public EU legal documents",
            "accessibility_status": "public_legal_text_no_gis",
        },
        {
            "source_id": "AUTONOMOUS_COMMUNITY_REGISTRIES",
            "organization": "Spanish Autonomous Communities (Andalucía REDIAM, Comunitat Valenciana, Castilla-La Mancha, Canarias, etc.)",
            "official_url": "Regional environmental portals (per Autonomous Community)",
            "dataset_title": "Regional Waste Facility Inventories, Closure Records & Environmental Inspections",
            "access_method": "Heterogeneous regional portals / PDFs / Sede Electrónica",
            "geographic_coverage": "Regional (fragmented across 17 Autonomous Communities)",
            "temporal_coverage": "Heterogeneous",
            "publication_or_update_date": "Varies by region",
            "available_identifiers": "NIMA, regional expediente/permit IDs",
            "coordinate_or_geometry_availability": "Varies by region",
            "permit_info_availability": "Yes (regional permits & closures)",
            "enforcement_info_availability": "Partial (inspection/sanction bulletins not centralized in machine-readable GIS)",
            "download_size": "N/A",
            "license_and_usage": "Varies by regional open data portal",
            "accessibility_status": "fragmented_manual_review_required",
        },
    ]


def probe_miteco_download(
    download_urls: list[str],
    out_zip_path: Path,
    timeout_s: int = 20,
) -> tuple[bool, str, int]:
    """Attempt bounded download of official MITECO shapefile ZIP."""
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    last_err = "no_urls_provided"
    for url in download_urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "WasteWatchAI-AcademicAudit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = resp.read()
            if len(data) > 1000 and data[:2] == b"PK":
                out_zip_path.write_bytes(data)
                return True, f"downloaded_from:{url}", len(data)
            last_err = f"non_zip_response_from:{url}_bytes={len(data)}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{exc}"
    return False, last_err, 0


def save_regulatory_registry(records: list[dict[str, Any]], out_csv: Path) -> pd.DataFrame:
    df = pd.DataFrame(records)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
