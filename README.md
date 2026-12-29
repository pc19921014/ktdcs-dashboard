# HKDC Dashboard

KTDCS P1 Peak Capacity, Makeup Water, chiller oil temperature, oil pressure, and chiller current dashboard.

## Run

```powershell
python -m pip install -r requirements.txt
streamlit run artifacts\ktdcs_dashboard.py --server.port 8501
```

Open http://localhost:8501

## What is included

- `artifacts/ktdcs_dashboard.py` — dashboard
- `.streamlit/config.toml` — light theme
- `artifacts/analysis/p1_capacity_half/known_schedule/out/` — 2026 monthly peaks, 2026 hourly cache, 2027 HKO P50/P90 forecast
- `artifacts/pm/makeup_water/dashboard_cases.parquet` — four makeup-water cases
- `artifacts/pm/chiller_condition/dashboard_units.parquet` — oil temperature, oil pressure, and motor FLA% for the chiller pages
- `20240913_NP_Integration/Trained_Model/` — NP MPC picker and power models
- `20240913_NP_Integration/Input/parameter/20260821 NDCS boundarySetting.xlsx` — chiller bounds

## Optional plant CSVs

The picker uses table-median power when these files exist:

- `C:\PM\Data\NP Dataset\chiller\NP Chiller Evaluation.csv`
- `C:\PM\Data\NP Dataset\chiller\NP WCC Power.csv`

Override the folder with `NP_DATA_ROOT`. If the files are missing, the dashboard still runs on the raw power curves.
