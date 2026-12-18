# GreenOps AI: Agentic System

LangGraph pipeline that takes an ML anomaly detection and returns a full bilingual (Arabic / English) analysis: it decides whether the excess consumption is a probable operational outlier, a justified seasonal peak, or uncertain due to incomplete evidence.

```python
from agentic_system.workflow import run_greenops_pipeline

response = run_greenops_pipeline(ml_data)   # MLAnomalyOutput -> GreenOpsAnalysisResponse
```

The backend (`POST /analyze` in `backend/main.py`) calls this function. If the pipeline raises (for example the LLM is down), the backend falls back to its own deterministic analysis, so the API always answers.

## Architecture

```
START -> initial_investigation -> evidence_validation --(more evidence possible)--> conditional_investigation
                                        |                                                  |
                                        |<-------------------------------------------------+   (bounded loop)
                                        '--(sufficient / exhausted)--> final_decision -> reporting -> output_validation -> END
```

| Node | File | LLM calls | Role |
|---|---|---|---|
| `initial_investigation` | `investigation.py` | 0 | Runs the 4 database tools in parallel and records bilingual steps and per-tool status. |
| `evidence_validation` | `validation.py` | 0 | **Evidence Validation Layer.** Judges completeness, reliability and consistency independently, then plans follow-up investigation (if any is possible). |
| `conditional_investigation` | `investigation.py` | 0 | Runs the planned follow-up actions with the existing tools, then returns to validation. |
| `final_decision` | `analysis.py`, `decision.py` | 0 | Builds verified facts and makes the **only** classification decision, with a rule id and bilingual reasons. |
| `reporting` | `reporting.py` | 1 (+1 retry on malformed output) | **Guarded Reporting Agent.** Writes narrative only; never classifies. |
| `output_validation` | `reporting.py`, `guardrails.py` | 0 | Last gate: checks the response against the Python decision, repairs or rejects. |

Shared state: `state.py`. Thresholds and the LLM factory: `config.py`.

### Evidence validation (`validation.py`)

| Dimension | Question | Levels |
|---|---|---|
| `completeness` | Is the evidence needed for a classification present? Weather and reliable peers are required; history is supporting. | `COMPLETE` / `PARTIAL` / `INSUFFICIENT` |
| `reliability` | Did tools run? Are values plausible? Are there enough peer observations? Is the ML input itself coherent? | `HIGH` / `MEDIUM` / `LOW` |
| `consistency` | Do weather and peer evidence point to the same interpretation? | `CONSISTENT` / `CONFLICTING` / `NOT_ASSESSABLE` |

Also produced: `missing_evidence`, `validation_warnings`, `conflicts`, `failed_tools`, and `can_classify` (`completeness != INSUFFICIENT` and `reliability != LOW`).

Peer reliability is judged from the number and validity of peer observations, **not** from the DB tool's `evidence_strength`. That field measures how far the target sits above its peers, so peers moving *with* the target always come back `LOW`. It is used only as a signal on the outlier path.

### Dynamic investigation

Deterministic rules plus a LangGraph conditional edge; no LLM. Actions use only the existing tools:

| Trigger | Action |
|---|---|
| A tool raised an exception | `retry:<tool>` (once, `TOOL_RETRY_LIMIT`) |
| History unusable/thin and cut off by the row limit | `expand_meter_history` (limit 12 -> 48) |
| Extreme weather but only this building is elevated | `peer_persistence`: re-run the peer comparison at earlier observations |
| Mild weather but peers rose with the building | `weather_lookback`: read weather at earlier observations |

Missing weather/peer data at the anomaly timestamp has no alternative tool, so it is reported as unrecoverable. Investigation stops when evidence is sufficient, nothing more can be done, or `MAX_INVESTIGATION_ROUNDS` (2) is reached; the stop reason is recorded. Every follow-up appears as an extra bilingual investigation step.

### Final decision (`decision.py`)

`TRUE_OPERATIONAL_OUTLIER`, `SEASONAL_PEAK` or `UNCERTAIN`, each with a `decision_rule` id. A definite class is impossible unless `can_classify` is true and no unresolved conflict remains. `verdict_hint` is kept as an alias of the final classification.

### Guarded reporting (`reporting.py`, `guardrails.py`)

Gemini receives the final classification as fixed and returns a `ReportNarrative` (summary body, hypotheses with `evidence_refs`, up to 2 extra recommendations). It has no classification field. Python then:

- adds the classification label itself; `UNCERTAIN` always gets the `PRELIMINARY ASSESSMENT` prefix the frontend keys on;
- sets `confirmed_findings` to the verified facts only;
- checks every LLM item and replaces failures with deterministic text (no re-prompting): unsupported numbers, unsupported saving/impact claims, overconfident wording, naming a different class, interventions when the case is not a confirmed outlier, EN/AR number mismatch, wrong-language text, hypotheses citing unavailable evidence;
- labels each hypothesis with its supporting evidence (`explanation_sources`) or as unsupported;
- always puts a deterministic first recommendation (verification-first for `UNCERTAIN`, monitoring for `SEASONAL_PEAK`);
- runs `output_validation`, which re-checks the assembled response and rebuilds it deterministically if anything fails.

The checks are regex/number heuristics, not semantic understanding. They are deliberately conservative.

### API additions (all optional, backward compatible)

`anomaly_type` accepts `UNCERTAIN` (and now defaults to it); `decision_rule`; `evidence_quality`; `evidence.explanation_sources`.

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

All tests use mock or synthetic data and fake the LLM. They check agent behaviour, not real-world model accuracy.

| File | Covers |
|---|---|
| `mock_world.py` | Scripted stand-in for `db_tools` that counts every tool call |
| `test_validation.py` | The three validation dimensions |
| `test_decision.py` | Every decision rule; weak evidence never becomes a class |
| `test_dynamic_investigation.py` | Retries, history expansion, conflict follow-ups, round limit, no extra work when evidence is sufficient |
| `test_guardrails.py` | Hostile LLM output, hypothesis labelling, output-validation repair |
| `test_reporting.py`, `test_workflow.py` | Structured output, one LLM call, API integration, `UNCERTAIN` end to end |
| `test_tools.py`, `test_investigation.py`, `test_analysis.py`, `test_review_fixes.py` | Existing coverage |

## Constraints followed

- `run_greenops_pipeline(ml_data)` and the backend integration are unchanged; the backend fallback still triggers if the LLM is down.
- `shared/schemas.py` changes are additive and optional, except the `anomaly_type` default (`UNCERTAIN`) and the new `UNCERTAIN` value.
- No new SQL; only `backend/db_tools.py` functions are used. The only tool-wrapper change is an optional `limit` argument (default unchanged).
- One LLM call per request (plus one retry on malformed output); no new agents.
