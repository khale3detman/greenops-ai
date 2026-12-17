# Agentic AI System — GreenOps AI

The Agentic AI module is the investigation and reasoning layer of **GreenOps AI**.

While the Machine Learning component detects abnormal energy consumption, the Agentic AI system investigates the detected anomaly, gathers supporting evidence, evaluates possible causes, and generates an evidence-based explanation.

Its main purpose is to distinguish between genuine operational energy waste and unusual consumption caused by legitimate factors such as weather conditions or building activity.

**The system does not automatically classify every energy spike as waste.** It uses available evidence and Python-based validation to determine the final outcome.

---

## Responsibilities

The `agentic_system/` module is responsible for:

- Investigating detected energy anomalies.
- Collecting relevant building, meter, weather, and peer-building data.
- Validating the reliability and completeness of collected evidence.
- Analyzing evidence using Python-based decision rules.
- Generating possible explanations supported by the available evidence.
- Producing structured bilingual reports (Arabic and English).

---

## Architecture

The module follows a structured workflow:

```text
ML Anomaly Output
       |
       v
Investigation
       |
       v
Evidence Validation
       |
       v
Python-Based Analysis
       |
       v
Reporting
       |
       v
GreenOps Analysis Response
```

### 1. Investigation

The Investigation component gathers contextual information about the detected anomaly.

It uses the available tools to retrieve:

- **Building Profile:** Building characteristics and operational information.
- **Meter History:** Historical energy consumption readings.
- **Weather Context:** Weather conditions around the anomaly timestamp.
- **Peer Comparison:** Consumption patterns from comparable buildings.

The investigation process can retry failed tool calls and expand the meter-history retrieval when additional historical context is needed.

### 2. Evidence Validation

Before the analysis stage, collected evidence is checked for reliability and consistency.

This stage helps identify:

- Missing or unavailable information.
- Invalid or inconsistent values.
- Insufficient evidence for a confident conclusion.
- Evidence that should not be treated as confirmed findings.

This prevents the system from treating incomplete or unreliable information as established facts.

### 3. Python-Based Analysis

Python is responsible for the final analytical decision.

The analysis evaluates the available evidence and determines whether the anomaly represents:

- `TRUE_OPERATIONAL_OUTLIER` — Evidence supports an abnormal operational consumption pattern.
- `SEASONAL_PEAK` — The consumption increase is reasonably explained by seasonal or environmental conditions.
- `UNCERTAIN` — Available evidence is insufficient to reach a reliable conclusion.

The final classification is determined by the Python analysis logic, not by the language model.

### 4. Reporting

The Reporting component generates the final structured explanation.

It uses Gemini to help select and formulate possible explanations based on the evidence and analysis results.

The language model is not responsible for changing:

- The final anomaly classification.
- Validated factual findings.
- Numerical analysis results.

The reporting stage also supports Arabic and English output to make the results accessible to different users.

---

## Investigation Tools

The Agentic AI module integrates with the following data-retrieval tools:

| Tool | Purpose |
|---|---|
| `get_building_profile()` | Retrieves building information. |
| `get_meter_history()` | Retrieves historical meter readings. |
| `get_weather_context()` | Retrieves weather information. |
| `compare_peer_buildings()` | Compares consumption with similar buildings. |

These tools provide the contextual evidence required for anomaly investigation.

---

## Technology Stack

- **Python** — Investigation logic, evidence validation, analysis, and workflow implementation.
- **LangGraph** — Workflow orchestration.
- **LangChain** — Language-model integration and structured output.
- **Google Gemini** — Explanation generation and reporting assistance.
- **Pydantic** — Structured data validation and response models.

---

## Design Principles

The Agentic AI system follows several important principles:

1. **Evidence-Based Reasoning:** Conclusions should be supported by retrieved evidence.
2. **Python-Controlled Decisions:** The final classification is determined by Python logic.
3. **Separation of Responsibilities:** Investigation, validation, analysis, and reporting are separate stages.
4. **Uncertainty Awareness:** Missing or insufficient evidence should not be converted into a confirmed finding.
5. **Controlled LLM Usage:** Gemini assists with explanations rather than making authoritative analytical decisions.
6. **Bilingual Reporting:** Results are designed to be available in both Arabic and English.

---

## Module Structure

```text
agentic_system/
│
├── config.py
├── state.py
├── tools.py
├── investigation.py
├── analysis.py
├── reporting.py
├── output_validation.py
├── workflow.py
│
└── tests/
    ├── test_analysis.py
    ├── test_reporting.py
    └── test_review_fixes.py
```

### Main Files

| File | Responsibility |
|---|---|
| `config.py` | Configuration values and investigation settings. |
| `state.py` | Shared state used across workflow stages. |
| `tools.py` | Tool definitions and data-access integration. |
| `investigation.py` | Context collection and investigation logic. |
| `analysis.py` | Evidence-based analytical decisions. |
| `reporting.py` | Structured explanation and report generation. |
| `output_validation.py` | Final output validation. |
| `workflow.py` | LangGraph workflow definition and execution. |

---

## Integration Interface

The module exposes the following pipeline interface for integration with the GreenOps backend:

```python
run_greenops_pipeline(
    ml_data: MLAnomalyOutput
) -> GreenOpsAnalysisResponse
```

**Input:** `MLAnomalyOutput` — The anomaly information generated by the Machine Learning component.

**Output:** `GreenOpsAnalysisResponse` — The structured result containing the investigation findings, final classification, explanations, and recommendations.

The module follows the shared project schemas and is designed to integrate with the existing backend without changing the shared response contract.

---

## Testing

The module includes tests for its main analytical and reporting behavior.

The tests are intended to verify:

- Python-based anomaly classification.
- Handling of insufficient or missing evidence.
- Reporting behavior and structured outputs.
- Output validation.
- Protection against unsupported explanations.

Run the tests from the project root:

```bash
pytest agentic_system/tests -q
```

Check Python compilation:

```bash
python -m compileall -q agentic_system
```

---

## Role in GreenOps AI

The Agentic AI module transforms anomaly detection into contextual energy investigation.

Instead of simply reporting that energy consumption is unusually high, it investigates **why** the increase may have happened, evaluates the available evidence, and communicates the result in an understandable report.

**GreenOps AI — Don't just monitor resources. Understand them.**
