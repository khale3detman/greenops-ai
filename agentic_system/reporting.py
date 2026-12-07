"""Classification & Bilingual Reporting Agent (node 3 of the workflow).

Exactly ONE LLM call. The LLM classifies the anomaly and writes the narrative through
`.with_structured_output(GreenOpsAnalysisResponse)`. Afterwards every field that must be
factual (ml_detection, investigation_steps, peer_benchmark, simulator_params, ids) is
overwritten from deterministic data, so the model can never change a number.
"""
import json
import logging
from typing import List, Tuple

from shared.schemas import (
    ActionRecommendation,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    InvestigationStep,
    MLAnomalyOutput,
    PeerBenchmarkResult,
)

from . import config
from .analysis import EvidenceAnalysis
from .state import GreenOpsState

logger = logging.getLogger("greenops_agents")

SYSTEM_PROMPT = """You are the Classification & Bilingual Reporting Agent of GreenOps AI, an energy \
management system for educational buildings. Decide whether an electricity anomaly is real \
operational waste or a justified seasonal peak, then write the report.

CLASSIFICATION
- TRUE_OPERATIONAL_OUTLIER: the excess is isolated to this building (peers normal) and NOT explained by weather.
- SEASONAL_PEAK: the excess is explained by extreme weather and/or moves together with peer buildings, \
or the deviation is minor. This must NOT raise a false alarm.
- `verdict_hint` is a rule-based suggestion. Follow it unless the facts clearly contradict it. \
If it is UNCERTAIN, decide conservatively from the facts, and state the uncertainty and the \
missing evidence in possible_explanations.

EVIDENCE RULES (critical)
- evidence.confirmed_findings_*: ONLY statements directly supported by `verified_facts_*`. \
Never put causes here.
- evidence.possible_explanations_*: hypotheses and likely causes (for example an HVAC schedule override). \
Phrase them with hedging ("may", "possible"). Never present them as proven.
- Do not invent numbers, buildings, or measurements that are not in the input.
- The *_en and *_ar lists must have the same length and the same meaning, item by item.

OUTPUT
- Natural, professional Arabic (Modern Standard) and English.
- executive_summary_* start with "TRUE OPERATIONAL OUTLIER:" or "JUSTIFIED SEASONAL PEAK:" \
(and the Arabic equivalent).
- recommendations: 1 to 3 items, priority 1 = highest, concrete and actionable. For SEASONAL_PEAK \
recommend monitoring only (no corrective action).
- Copy ml_detection, investigation_steps, peer_benchmark and simulator_params from the input unchanged; \
they are overwritten downstream anyway."""


def build_payload(ml: MLAnomalyOutput, steps: List[InvestigationStep],
                  peer: PeerBenchmarkResult, a: EvidenceAnalysis) -> str:
    """The data the LLM sees: verified facts + hint + the already-built objects."""
    return json.dumps({
        "ml_detection": ml.model_dump(),
        "verdict_hint": a.verdict_hint,
        "verified_facts_en": a.facts_en,
        "verified_facts_ar": a.facts_ar,
        "missing_evidence": a.missing_evidence,
        "investigation_steps": [s.model_dump() for s in steps],
        "peer_benchmark": peer.model_dump(),
    }, ensure_ascii=False, indent=2)


def build_simulator(ml: MLAnomalyOutput, anomaly_type: str) -> ImpactSimulatorParams:
    """What-if numbers from the schema defaults. A seasonal peak has no waste to save."""
    fields = ImpactSimulatorParams.model_fields
    tariff = fields["tariff_rate"].default
    co2 = fields["co2_factor"].default
    rate = fields["default_reduction_rate"].default
    excess = ml.excess_kwh if anomaly_type == "TRUE_OPERATIONAL_OUTLIER" else 0.0
    saved = round(excess * rate, 2)
    return ImpactSimulatorParams(
        excess_kwh=excess, tariff_rate=tariff, co2_factor=co2, default_reduction_rate=rate,
        potential_energy_savings_kwh=saved,
        potential_cost_savings=round(saved * tariff, 2),
        potential_co2_reduction_kg=round(saved * co2, 2))


def _align(en: List[str], ar: List[str]) -> Tuple[List[str], List[str]]:
    n = min(len(en), len(ar))      # keep only items that exist in both languages
    return en[:n], ar[:n]


def finalize(raw: GreenOpsAnalysisResponse, ml: MLAnomalyOutput, steps: List[InvestigationStep],
             peer: PeerBenchmarkResult, a: EvidenceAnalysis) -> GreenOpsAnalysisResponse:
    """Overwrite factual fields, repair the evidence lists, and validate the final object."""
    ev = raw.evidence
    c_en, c_ar = _align(ev.confirmed_findings_en, ev.confirmed_findings_ar)
    p_en, p_ar = _align(ev.possible_explanations_en, ev.possible_explanations_ar)
    if not c_en:                                   # never return an empty confirmed section
        c_en, c_ar = a.facts_en, a.facts_ar
    recs: List[ActionRecommendation] = sorted(raw.recommendations, key=lambda r: r.priority)

    data = raw.model_dump()
    data.update(
        scenario_id=f"custom_{ml.building_id}_{ml.timestamp}",
        from_cache=False,
        ml_detection=ml.model_dump(),
        investigation_steps=[s.model_dump() for s in steps],
        peer_benchmark=peer.model_dump(),
        evidence=EvidenceReport(
            confirmed_findings_en=c_en, confirmed_findings_ar=c_ar,
            possible_explanations_en=p_en, possible_explanations_ar=p_ar).model_dump(),
        recommendations=[r.model_dump() for r in recs],
        simulator_params=build_simulator(ml, raw.anomaly_type).model_dump(),
    )
    return GreenOpsAnalysisResponse.model_validate(data)


def generate_report(ml: MLAnomalyOutput, steps: List[InvestigationStep], peer: PeerBenchmarkResult,
                    a: EvidenceAnalysis, llm=None) -> GreenOpsAnalysisResponse:
    """One structured LLM call (+1 retry if the output is malformed)."""
    llm = llm or config.get_llm()
    structured = llm.with_structured_output(GreenOpsAnalysisResponse)
    messages = [("system", SYSTEM_PROMPT), ("human", build_payload(ml, steps, peer, a))]
    last_error: Exception = RuntimeError("LLM returned no structured output")
    for attempt in range(1, config.LLM_MAX_ATTEMPTS + 1):
        try:
            raw = structured.invoke(messages)
            if raw is None:
                raise ValueError("structured output was empty")
            if not isinstance(raw, GreenOpsAnalysisResponse):
                raw = GreenOpsAnalysisResponse.model_validate(raw)
            return finalize(raw, ml, steps, peer, a)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Report generation attempt %d failed: %s", attempt, exc)
    raise last_error     # backend/main.py catches this and uses its deterministic fallback


def reporting_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: reads the facts and steps, writes `final_response`."""
    response = generate_report(
        state["ml_data"], state["investigation_steps"], state["peer_benchmark"], state["analysis"])
    return {"final_response": response}