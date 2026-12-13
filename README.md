# COSMOS (AstroSleep)

**Astronaut Fatigue Prediction & Mission Readiness Decision-Support System**

COSMOS (AstroSleep) combines wearable telemetry (heart rate, HRV, sleep), orbital environmental conditions (cabin CO₂, lux, 90-minute sunlight/eclipse cycles), circadian rhythms, and mission schedules to generate a **12-hour cognitive readiness forecast**, detect task conflicts, and recommend safer schedules.

---

## Key Features

- **Centralized Feature Engineering (`src/feature_engineering.py`)**: Single source of truth (`SCHEMA_VERSION = 2.0.0`) for 24 validated physiological, circadian, and orbital features shared identically between training and inference.
- **Dual LightGBM ML Engine (`src/predictor.py`)**:
  - **3-Class Fatigue Classifier** (`Low`, `Moderate`, `High`)
  - **Horizon-Aware 12-Hour Readiness Forecaster** (predicts hourly readiness 0–100% with per-horizon MAE uncertainty)
- **Real 72-Hour Sleep Debt Tracking (`src/database.py`)**: SQLite-backed per-astronaut sleep history with automatic packet deduplication.
- **Deterministic Conflict-Free Scheduler (`src/scheduler.py`)**: Locks `CLEARED` slots, prioritizes high-workload conflicts (`72%` High / `58%` Moderate / `40%` Low), prevents overlaps, and marks unplaceable tasks `DEFERRED`.
- **Hybrid AI Countermeasures (`src/adaption_ai.py`)**: Integrates **Adaption Labs AI** with Pydantic validation, 2s fast timeout, and a deterministic **Rule-Based Fallback** (`AI Generated` vs. `Rule-Based Fallback`).
- **Interactive Mission Control Dashboard (`frontend/index.html`)**: Live Plotly 12-hour readiness curve, Baseline vs. What-If recovery simulator, custom task editor, and SQLite run history.

---

## System Architecture

```mermaid
flowchart LR
    UI["Plotly Mission Control UI (frontend/index.html)"] -->|POST /mission-analysis| API["FastAPI Backend (app/api.py)"]
    API --> DB["SQLite 72h Sleep History (src/database.py)"]
    API --> FE["Shared Feature Schema v2.0.0 (src/feature_engineering.py)"]
    FE --> PRED["LightGBM Classifier + 12h Forecaster (src/predictor.py)"]
    PRED --> SCHED["Deterministic Scheduler (src/scheduler.py)"]
    PRED --> AI["Adaption Labs AI + Fallback (src/adaption_ai.py)"]
    SCHED --> API
    AI --> API
```

---

## ML Validation (Leakage-Free, Astronaut-Grouped Split)

Evaluated on an untouched 15% astronaut-grouped test set from 51,840 synthetic hourly observations (60 astronauts × 36 days):

| Model | Metric | Score | Baseline |
| --- | --- | --- | --- |
| **3-Class Fatigue Classifier** | Test Accuracy | **73.06%** | 46.04% (Majority Class) |
| **3-Class Fatigue Classifier** | Macro F1 | **0.7288** | — |
| **12-Hour Forecaster** | Test MAE | **6.303** | 10.411 (Persistence) |
| **12-Hour Forecaster** | Test RMSE | **8.032** | — |

> **Note**: All training data is synthetic (grounded in the Borbély two-process sleep model and NASA fatigue literature) and is intended for prototype decision-support only—not flight-certified medical guidance.

---

## Quick Start (Local)

### 1. Activate Environment & Install Dependencies
```powershell
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
Copy `.env.example` to `.env` and add `ADAPTION_API_KEY` if using live Adaption Labs AI (otherwise the system automatically uses `Rule-Based Fallback`).

### 3. Run the Dashboard
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

---

## Training & Testing

- **Regenerate 50k+ Leakage-Free Dataset**:
  ```powershell
  .\.venv\Scripts\python.exe ml\generate_50k_dataset.py
  ```
- **Retrain Classifier & 12h Forecaster**:
  ```powershell
  .\.venv\Scripts\python.exe ml\train_lgbm.py
  ```
- **Run Automated Test Suite (16 tests)**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/ -v
  ```

---

## Deployment Notes

- **Start Command**: `uvicorn app.api:app --host 0.0.0.0 --port $PORT`
- **SQLite Persistence**: `data/astrosleep.db` is stored locally; ephemeral cloud filesystems (such as Render free tier) reset SQLite on restart.
