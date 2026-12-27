# Real-World Agricultural Datasets (`data/`)

Raw downloaded datasets are kept under `data/raw/` (**gitignored** so large files and external archives are never committed to GitHub). Processed compact daily splits live in `data/processed/`. Full provenance, checksums, and licensing are tracked in [`data/sources/dataset_manifest.json`](sources/dataset_manifest.json).

## Dataset Status

| ID | Dataset | Status | Source |
|---|---|---|---|
| A | **Berambadi / Bechanahalli (2016–2025)** | **Downloaded & Processed** (15 files, CC-BY-4.0) | [Zenodo `22115379`](https://zenodo.org/records/22115379) *(Note: prompt-cited `17142755` resolved to an unrelated EEG document)* |
| B | **EcoIrrigate Kolkata (Jan–Apr 2025)** | Documented (manual download required) | Mendeley Data (`CC-BY-4.0`); companion repo `github.com/spyder0010/EcoIrrigate` *(Note: prompt-cited `18654453` resolved to an unrelated rat PBMC dataset)* |
| C | **CIMMYT Wheat Supplemental Irrigation** | Documented (manual download required) | [hdl.handle.net/11529/10548945](https://hdl.handle.net/11529/10548945) |
| D | **NISAR L4 100m Soil Moisture (Beta v1.0.0)** | Documented (authenticated portal) | [bhoonidhi.nrsc.gov.in](https://bhoonidhi.nrsc.gov.in/) (surface moisture only, not root-zone ground truth) |
| E | **Open-Meteo Historical Weather & FAO-56 ET0** | **Downloaded** (3,469 days Berambadi; 120 days Kolkata) | [open-meteo.com](https://open-meteo.com/) (reconstructed archive, not forecast-vintage) |

## Reproducing Download & Processing

```powershell
cd D:\Agri\smart_irrigation
.\.venv\Scripts\python.exe -m data_pipeline.fetch_datasets
.\.venv\Scripts\python.exe -m data_pipeline.process_berambadi
```

## Important Rules
- Raw datasets are **never** merged into one fake farm history.
- Berambadi provides environmental/moisture telemetry — it does **not** contain crop-specific irrigation action logs or grain yields.
- Real-data validation results are always reported separately from synthetic controller simulations.
