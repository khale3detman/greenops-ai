# GreenOps AI — Evidence-Based Autonomous Building Energy Intelligence

**Submission for AOU AI Summit 2026** | Faculty of Computer Studies, Arab Open University (Egypt Branch)

GreenOps AI eliminates false-positive energy alerts in smart buildings by combining **Machine Learning load forecasting** with an **Agentic AI Investigator (LangGraph + Gemini)**. Instead of firing blind alarms whenever electricity consumption spikes, an autonomous 5-step investigation agent cross-checks historical meter readings, outdoor weather conditions, and peer buildings to distinguish **true operational waste** from **justified seasonal peaks**.

---

## Live Deployment Links

- **Live Bilingual Dashboard (Streamlit):** https://greenops-ai.streamlit.app/
- **Live Backend API (Railway):** https://greenops-ai-production.up.railway.app
- **Interactive API Docs (Swagger):** https://greenops-ai-production.up.railway.app/docs

---

## System Architecture

```text
[Building Meter & Weather Data]
             │
             ▼
┌─────────────────────────┐
│   1. ML Forecasting     │  XGBoost / Random Forest / Baselines
│   (ml_pipeline/)        │  Flags abnormal hourly kWh deviations
└────────────┬────────────┘
             │ anomalies.csv / JSON payload
             ▼
┌─────────────────────────┐
│   2. FastAPI + SQLite   │  REST endpoints (/analyze, /scenarios, /timeseries)
│   (backend/)            │  Deterministic fallback if LLM quota/network fails
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   3. LangGraph + Gemini │  5-Step Evidence-Based Investigator:
│   (agents/)             │  Profile -> History -> Weather -> Peer Benchmark -> Verdict
└────────────┬────────────┘
             │ Structured Bilingual Report (EN / AR)
             ▼
┌─────────────────────────┐
│   4. Streamlit UI       │  Arabic (RTL) & English (LTR), CSV Upload,
│   (frontend/)           │  Plotly Charts & What-If Savings Simulator
└─────────────────────────┘
```

---

## ML Pipeline Evaluation Results

Evaluated across 3 educational buildings (3,509 hourly test samples per building) comparing 5 forecasting models:

| Building ID | Best Model | Test MAE (kWh) | Test RMSE (kWh) | CV-RMSE | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Rat_education_Lee** | **XGBoost** | **63.13** | **79.03** | **18.11%** | Strong forecasting accuracy on stable schedules; detected 7 true operational anomalies. |
| **Rat_education_Kathryn** | Seasonal Naive (168h) | 81.04 | 162.42 | 32.38% | Non-seasonal schedule shifts increase ML-only error, proving the need for Agentic verification. |
| **Rat_education_Theo** | Seasonal Naive (168h) | 70.46 | 130.32 | 36.82% | Sharp occupancy regime changes cause false alarms without weather and peer context. |

---

## Key Features

- **5-Step Autonomous Investigation:** Uses `get_building_profile`, `get_meter_history`, `get_weather_context`, and `compare_peer_buildings` backed by SQLite evidence before generating conclusions.
- **Zero-Hallucination Guardrails:** Separates **Confirmed Findings** (backed by data) from **Possible Explanations** (hypotheses requiring facility inspection), and downgrades confidence cleanly when peer or weather data is sparse.
- **Full Bilingual Support (Arabic RTL & English LTR):** Native Arabic and English executive summaries, investigation logs, recommendations, and interactive UI.
- **Live CSV Batch Investigation:** Upload real ML output (`ml_pipeline/outputs/anomalies.csv`) directly in the dashboard to trigger live Gemini + LangGraph investigations.
- **What-If Impact Simulator:** Interactive slider to estimate potential kWh, cost, and CO2 savings.

---

## Repository Structure

```text
greenops-ai/
├── backend/          # FastAPI application, SQLite database (greenops.db), and API routes
├── agents/           # LangGraph workflow, Gemini integration, tools, and deterministic fallback
├── frontend/         # Bilingual Streamlit dashboard with CSV upload and Plotly visualizations
├── ml_pipeline/      # EDA, feature engineering, model training/evaluation, and anomaly outputs
├── shared/           # Shared Pydantic schemas and data contracts
├── tests/            # Pytest suite covering API endpoints, edge cases, and fallback logic
└── Dockerfile        # Container configuration for cloud deployment
```

---

## Running Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Set your Gemini API key:**
   ```bash
   export GOOGLE_API_KEY="your_api_key_here"
   ```
3. **Start the FastAPI backend:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
4. **Start the Streamlit frontend (in a second terminal):**
   ```bash
   streamlit run frontend/app.py
   ```
