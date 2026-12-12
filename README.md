# AstroSleep (`starforge-cosmos`)

Astronaut fatigue classification, 12-hour readiness forecasting, automatic task rescheduling, What-If simulation, and countermeasure planning built with **FastAPI**, **LightGBM**, **SQLite**, **Plotly**, and **Adaption Labs AI**.

## Architecture Flow
1. **Inputs:** Wearable telemetry (HR, HRV RMSSD, sleep), orbital cabin environment (lux, CO₂ ppm, orbital phase), and scheduled mission tasks.
2. **ML & Forecast:** Feature alignment → **LightGBM** classifier (`Low`, `Moderate`, `High`) → **12-hour readiness curve**.
3. **Decision & Action:** Automatic task conflict detection & rescheduling (`src/scheduler.py`), What-If interventions, Adaption Labs AI countermeasures (`src/adaptation_ai.py`), and SQLite persistence (`src/database.py`).
4. **Dashboard:** Interactive dark-mode Mission Control UI with Plotly graphs at `http://127.0.0.1:8000/`.

## Quick Start (PowerShell)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload