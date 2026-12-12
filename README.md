# AstroSleep — Circadian Fatigue & Mission Readiness Engine

AstroSleep is a real-time circadian rhythm modeling, cognitive fatigue forecasting, and mission schedule optimization platform built for the **StarForge 2026 Hackathon**. It combines a LightGBM fatigue classifier, a 12-hour Borbély two-process readiness forecaster, constraint-based task rescheduling, and Adaption Labs AI countermeasure generation.

---

## Architecture & Project Structure

```text
starforge-cosmos/
├── app/
│   └── api.py               # FastAPI server & REST endpoints
├── frontend/
│   └── index.html           # Interactive mission dashboard & what-if UI
├── ml/
│   └── train_lgbm.py        # LightGBM feature engineering & model training
├── src/
│   ├── scheduler.py         # Readiness threshold & conflict-aware rescheduler
│   └── adaptation_ai.py     # Adaption Labs light-therapy & countermeasure engine
├── requirements.txt         # Python dependencies
├── render.yaml              # Cloud deployment blueprint (Render)
└── .env                     # Local environment variables (gitignored)