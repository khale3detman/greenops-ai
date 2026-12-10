# GreenOps AI - Machine Learning Forecasting & Anomaly Detection Pipeline

This module forecasts hourly building electricity consumption (`kWh`) and flags **candidate operational anomalies** for downstream verification by the GreenOps Agentic Investigator (`agentic_system/`).

---

## 1. Model Selection Policy

- **Temporal Split (No Data Leakage):** Data is split chronologically into **60% Train**, **20% Validation**, and **20% Test** (`config.py`).
- **Baseline Exclusion Rule:** Reference baselines (`baseline_seasonal_naive_168h`, `baseline_hour_of_week_mean`) are evaluated strictly as **benchmarks** and are **excluded** from automated model selection (`BASELINES_FOR_REFERENCE` in `models.py`), because seasonal naive relies on actual lagged readings (`t - 168h`) rather than learned physical/calendar drivers.
- **Selection Criterion:** The supervised ML model (`Linear Regression`, `Random Forest`, or `XGBoost`) with the lowest **Validation MAE** is selected to generate `expected_kwh` on out-of-sample data.

---

## 2. Evaluation Metrics & Limitations

Models are evaluated using:
- **MAE (Mean Absolute Error, kWh):** Primary selection metric; directly interpretable in physical energy units (`kWh`).
- **RMSE (Root Mean Squared Error, kWh):** Penalizes large hourly forecasting errors.
- **CV-RMSE (%):** Scale-normalized error metric aligned with ASHRAE Guideline 14 building energy benchmarking.
- **Why `MAPE_%` is not used for decisions:** When building electricity consumption approaches zero during unoccupied hours or shutdowns, `MAPE` becomes mathematically distorted (producing >1,000% artifacts on near-zero denominators). **Weighted Absolute Percentage Error (`WAPE`)** is recommended as a scale-independent percentage metric in future iterations.

---

## 3. Anomaly Detection Policy (`Residual Method` vs. `Isolation Forest`)

- **Primary Decision Rule (Modified Z-Score on Relative Residuals):**
  - Relative residual: `r = (actual_kwh - expected_kwh) / expected_kwh`
  - Robust location & scale fit strictly on **Validation** residuals (`median` and `1.4826 * MAD`) to prevent test leakage.
  - Trigger thresholds (`config.py`): **`Z_THRESHOLD = 2.5`**, **`MIN_DEV_PCT = 15.0%`**, and **`MIN_CONSECUTIVE = 1`** hour so both sustained leaks and sharp single-hour operational spikes are captured for agentic verification.
- **Role of `Isolation Forest` (`isolation_forest_check`):**
  - Trained strictly on validation features (`rel_resid`, `hour`, `dayofweek`, `air_temperature`) and used **for comparative diagnostics only** (`iso_flag`). Final anomaly exports (`anomalies.csv` / `anomalies.json`) rely on the interpretable, threshold-calibrated Residual Method.

---

## 4. Running the Pipeline

    python -m ml_pipeline.run_pipeline
