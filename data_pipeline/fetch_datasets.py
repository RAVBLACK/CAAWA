"""Download official real agricultural datasets into data/raw/ and emit manifest.

Does NOT commit raw data to GitHub (data/raw/ is gitignored). Computes SHA256
checksums for downloaded files and records exact access status, versions, and
licenses in ``data/sources/dataset_manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

USER_AGENT = "CAAWA-Research/1.0 (Academic Smart Irrigation Project)"
RAW_DIR = Path("data/raw")
MANIFEST_PATH = Path("data/sources/dataset_manifest.json")


def _http_json(url: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: int = 120) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
    return h.hexdigest()


def fetch_zenodo_record(record_id: str, subdir: str, max_file_mb: float = 50.0) -> dict[str, Any]:
    api_url = f"https://zenodo.org/api/records/{record_id}"
    entry: dict[str, Any] = {
        "source_url": f"https://zenodo.org/records/{record_id}",
        "api_url": api_url,
        "status": "pending",
        "files_downloaded": [],
        "files_skipped": [],
    }
    try:
        data = _http_json(api_url)
        meta = data.get("metadata", {})
        entry["title"] = meta.get("title")
        entry["version"] = meta.get("version") or meta.get("publication_date")
        entry["doi"] = meta.get("doi") or data.get("doi")
        entry["license"] = (meta.get("license") or {}).get("id")
        entry["publication_date"] = meta.get("publication_date")

        target_dir = RAW_DIR / subdir
        for fobj in data.get("files", []):
            key = fobj["key"]
            size_mb = fobj["size"] / (1024 * 1024)
            dl_url = fobj["links"]["self"]
            if size_mb > max_file_mb:
                entry["files_skipped"].append({"file": key, "size_mb": round(size_mb, 2), "reason": "exceeds_cap"})
                continue
            dest = target_dir / key
            if dest.exists() and dest.stat().st_size == fobj["size"]:
                sha = hashlib.sha256(dest.read_bytes()).hexdigest()
            else:
                print(f"Downloading {subdir}/{key} ({size_mb:.2f} MB)...")
                sha = _download_file(dl_url, dest)
            entry["files_downloaded"].append({
                "file": key,
                "size_bytes": fobj["size"],
                "sha256": sha,
            })
        entry["status"] = "downloaded" if entry["files_downloaded"] else "metadata_only"
    except Exception as exc:
        entry["status"] = "unavailable"
        entry["error"] = str(exc)
    return entry


def fetch_open_meteo_daily(name: str, lat: float, lon: float, start: str, end: str) -> dict[str, Any]:
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,et0_fao_evapotranspiration"
        f"&timezone=Asia%2FKolkata"
    )
    dest = RAW_DIR / "open_meteo" / f"{name}_{start}_{end}.json"
    entry: dict[str, Any] = {
        "name": name,
        "source_url": url,
        "latitude": lat,
        "longitude": lon,
        "date_range": [start, end],
        "variables": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "et0_fao_evapotranspiration"],
        "units": {"temperature": "degC", "precipitation_sum": "mm", "et0_fao_evapotranspiration": "mm"},
        "license": "CC-BY-4.0 (Open-Meteo)",
        "status": "pending",
    }
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        sha = _download_file(url, dest, timeout=45)
        payload = json.loads(dest.read_text(encoding="utf-8"))
        n_days = len(payload.get("daily", {}).get("time", []))
        entry["status"] = "downloaded"
        entry["file"] = str(dest.as_posix())
        entry["records"] = n_days
        entry["sha256"] = sha
    except Exception as exc:
        entry["status"] = "unavailable"
        entry["error"] = str(exc)
    return entry


def main() -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Fetching Dataset A: Berambadi / Bechanahalli (verified Zenodo 22115379)...")
    berambadi = fetch_zenodo_record("22115379", "berambadi", max_file_mb=50.0)
    berambadi["id"] = "dataset_a_berambadi"
    berambadi["note"] = "Prompt-cited record 17142755 resolved to an unrelated EEG/synesthesia document; verified authentic record is Zenodo 22115379."
    berambadi["location"] = "Berambadi / Bechanahalli catchment, Mysore Plateau, Karnataka, India"
    berambadi["intended_use"] = [
        "soil moisture temporal prediction",
        "empirical sensor reliability estimation",
        "missing-data handling & anomaly analysis",
        "multi-depth root-zone estimation",
        "rainfall response analysis",
    ]
    berambadi["limitations"] = [
        "No crop-specific irrigation action logs or grain yield measurements.",
        "Yearly CSV files without temporal interpolation; sensor configs change over time.",
    ]

    print("Documenting Dataset B: EcoIrrigate Kolkata (Mendeley Data; Zenodo 18654453 unrelated)...")
    ecoirrigate = {
        "id": "dataset_b_ecoirrigate",
        "title": "EcoIrrigate: Multi-Sensor Soil Moisture Monitoring Dataset from Kolkata, India (Jan-Apr 2025)",
        "source_url": "https://data.mendeley.com/ (search EcoIrrigate Kolkata; companion code github.com/spyder0010/EcoIrrigate)",
        "license": "CC-BY-4.0",
        "status": "documented_manual_download_required",
        "note": "Prompt-cited DOI 10.5281/zenodo.18654453 resolved to an unrelated rat PBMC scRNA-seq dataset; authentic EcoIrrigate dataset is hosted on Mendeley Data.",
        "location": "Two experimental farms, Kolkata, India (22.57N, 88.36E)",
        "intended_use": [
            "raw-to-calibrated capacitive sensor calibration",
            "cross-site generalization validation",
            "external sensor-reliability testing",
        ],
        "limitations": [
            "110-day window (Jan-Apr 2025) may not cover monsoon extremes.",
            "No multi-plot scarce-reservoir control trajectories.",
        ],
        "files_downloaded": [],
    }

    print("Fetching Dataset E: Open-Meteo Historical Weather & FAO-56 ET0...")
    om_berambadi = fetch_open_meteo_daily("berambadi", 11.79, 76.59, "2016-01-01", "2025-06-30")
    om_kolkata = fetch_open_meteo_daily("kolkata", 22.57, 88.36, "2025-01-01", "2025-04-30")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [
            berambadi,
            ecoirrigate,
            {
                "id": "dataset_c_cimmyt_wheat",
                "title": "Unbalanced panel data from wheat fields in India: Supplemental irrigation and food system sustainability",
                "source_url": "https://hdl.handle.net/11529/10548945",
                "location": "Multiple districts, India (CSISA / CIMMYT)",
                "sampling_frequency": "Seasonal / field-trial panel",
                "license": "CIMMYT Dataverse terms (verify before redistributing raw files)",
                "status": "documented_manual_download_required",
                "intended_use": ["Check crop-benefit sensitivity assumptions against supplemental irrigation yield data."],
                "limitations": ["No continuous sensor readings or daily irrigation trajectories."],
            },
            {
                "id": "dataset_d_nisar_bhoonidhi",
                "title": "NISAR ISRO Level-4 100m Soil Moisture Product (Beta v1.0.0)",
                "source_url": "https://bhoonidhi.nrsc.gov.in/",
                "location": "India landmass",
                "spatial_resolution": "100m (GeoTIFF, WGS84)",
                "temporal_frequency": "Multiple passes per 12-day repeat cycle",
                "variables": ["volumetric_surface_soil_moisture (m3/m3)", "RQF (Retrieval Quality Flag)"],
                "license": "NRSC/ISRO Bhoonidhi portal terms (authenticated download required)",
                "status": "documented_auth_portal_required",
                "intended_use": ["Independent surface soil moisture check (NOT root-zone ground truth)."],
                "limitations": [
                    "Beta v1.0.0 APS product (S-band GCOV + SMAP L-band); requires login on Bhoonidhi.",
                    "Measures surface soil moisture only, not root-zone profile.",
                ],
            },
            {
                "id": "dataset_e_open_meteo",
                "title": "Open-Meteo Historical Weather Archive (Daily Precip, Temp, FAO-56 ET0)",
                "source_url": "https://open-meteo.com/",
                "status": "downloaded" if om_berambadi["status"] == "downloaded" else "partial",
                "series": [om_berambadi, om_kolkata],
                "limitations": [
                    "Reanalysis archive is reconstructed weather, NOT historical forecast-vintage data.",
                    "Used for ET0/rainfall response modeling; forecast errors remain explicitly modeled.",
                ],
            },
        ],
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest written to {MANIFEST_PATH}")
    print(f"  Berambadi:   {berambadi['status']} ({len(berambadi['files_downloaded'])} files)")
    print(f"  EcoIrrigate: {ecoirrigate['status']} ({len(ecoirrigate['files_downloaded'])} files)")
    print(f"  Open-Meteo:  Berambadi={om_berambadi['status']} ({om_berambadi.get('records', 0)} days), Kolkata={om_kolkata['status']} ({om_kolkata.get('records', 0)} days)")


if __name__ == "__main__":
    main()
