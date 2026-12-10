# GreenOps AI: Agentic System

LangGraph pipeline that takes an ML anomaly detection and returns a full bilingual (Arabic / English) analysis: it decides whether the excess consumption is a probable operational outlier, a justified seasonal peak, or uncertain due to incomplete evidence.

```python
from agentic_system.workflow import run_greenops_pipeline

response = run_greenops_pipeline(ml_data)   # MLAnomalyOutput -> GreenOpsAnalysisResponse
```

The backend (`POST /analyze` in `backend/main.py`) calls this function. If the pipeline raises (for example the LLM is down), the backend falls back to its own deterministic analysis, so the API always answers.

## Architecture

```
START -> investigation -> analysis -> reporting -> END
```

| Node | File | LLM calls | Role |
|---|---|---|---|
| `investigation` | `investigation.py` | 0 | **Investigation Agent.** Calls the 4 database tools in a fixed order and records every step in Arabic and English. |
| `analysis` | `analysis.py` | 0 | Evidence validation (plain Python, not a third agent). Produces verified facts, a rule-based `verdict_hint`, and the `PeerBenchmarkResult`. |
| `reporting` | `reporting.py` | 1 (+1 retry) | **Classification & Bilingual Reporting Agent.** Classifies the anomaly and writes the report via `.with_structured_output(GreenOpsAnalysisResponse)`. |

Shared state lives in `state.py`; thresholds and the LLM factory live in `config.py`.

### Investigation Agent

Tools (`tools.py`) are thin LangChain `@tool` wrappers over `backend/db_tools.py`. No SQL is written in this package.

1. `get_building_profile(building_id)`
2. `get_meter_history(building_id, timestamp)`
3. `get_weather_context(site_id, timestamp)`
4. `compare_peer_buildings(building_id, timestamp)`

**Design decision:** the tools are independent and deterministic, so they are invoked in code in a fixed order rather than chosen by an LLM. This avoids extra LLM calls, cost, and latency, and makes the evidence gathering reproducible. A failing tool never stops the pipeline; it is recorded as missing evidence.

### Evidence analysis

Only statements supported by data become verified facts (the ML finding, time of day, change vs. the previous reading, outdoor temperature, peer comparison). The rule-based hint (`verdict_hint`) follows conservative evidence rules:

- `SEASONAL_PEAK`: outdoor temperature is **known and extreme**, and either the deviation is minor (`< MINOR_DEVIATION_PCT`) or qualified peer buildings (`>= 2` with `MODERATE`/`HIGH` evidence strength) move in line with the target building.
- `TRUE_OPERATIONAL_OUTLIER`: outdoor temperature is **known and non-extreme**, qualified peer buildings (`>= 2` with `MODERATE`/`HIGH` evidence strength) are available, and the target building's deviation sits well above the peer average (`peer_gap_pct > PEER_TOLERANCE_PCT`).
- `UNCERTAIN`: missing or low-confidence evidence (including missing weather logs or insufficient peer buildings) or ambiguous cases — surfaced in the dashboard as a **`PRELIMINARY ASSESSMENT`** caution banner so operators verify missing logs before dispatching maintenance.

Thresholds are in `config.py` and mirror `backend/main.py`.

### Reporting Agent

Exactly one structured LLM call. The model receives the verified facts, the hint, and the already-built steps and peer benchmark. It writes:

- `confirmed_findings_*`: only statements backed by the verified facts.
- `possible_explanations_*`: hedged hypotheses, never presented as proven.
- Executive summaries, and 1 to 3 prioritized recommendations (monitoring only for `SEASONAL_PEAK`, verification-first for `UNCERTAIN` / `PRELIMINARY ASSESSMENT`).

After the call, `finalize()` overwrites every factual field (`ml_detection`, `investigation_steps`, `peer_benchmark`, `simulator_params`, ids) from deterministic data, aligns the Arabic and English lists item by item, and validates the final `GreenOpsAnalysisResponse`. The model can never change a number.

## Setup

From the repository root:

```bash
pip install -r requirements.txt
```

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Gemini API key (required for real LLM calls) |
| `GREENOPS_LLM_MODEL` | Optional model override (default is set in `config.py`) |

Never commit the key; `.env` is git-ignored.

## Running

Run everything from the repository root.

```bash
# Tests (LLM is faked: no API key, no quota used)
pytest agentic_system/tests

# Check that the Gemini model is reachable and supports structured output
python -m agentic_system.check_llm

# One real end-to-end call on scenario 01 (uses one call of your quota)
python -m agentic_system.try_live
```

## Tests

| File | Covers |
|---|---|
| `test_tools.py` | Tool wrappers over `db_tools` |
| `test_investigation.py` | Evidence collection and bilingual steps |
| `test_analysis.py` | Facts, verdict hint, peer benchmark |
| `test_reporting.py` | Structured output handling and `finalize()` |
| `test_workflow.py` | End-to-end pipeline, backend integration, and backend fallback when the LLM fails |

## Constraints followed

- `shared/schemas.py` is not modified.
- No new SQL; only `backend/db_tools.py` functions are used.
- `.with_structured_output(GreenOpsAnalysisResponse)` for the report.
- `confirmed_findings` and `possible_explanations` are kept separate.
- Investigation steps are recorded in Arabic and English.
- One LLM call per request (plus one retry on malformed output) and no extra agents.
