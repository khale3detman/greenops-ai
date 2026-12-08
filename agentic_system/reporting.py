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
- SEASONAL_PEAK: weather data is present and confirms the excess is explained by extreme weather and/or \
moves together with peer buildings (including minor aligned deviations). Never classify SEASONAL_PEAK when weather data is missing. This must NOT raise a false alarm.
- `verdict_hint` is a rule-based suggestion. Follow it unless the facts clearly contradict it. \
If it is UNCERTAIN, decide conservatively from the facts, and state the uncertainty and the \
missing evidence in possible_explanations.

EVIDENCE RULES (critical)
- evidence.confirmed_findings_*: these are replaced downstream by `verified_facts_*`, so just copy \
the verified facts. Never put causes here.
- evidence.possible_explanations_*: hypotheses and likely causes (for example an HVAC schedule override). \
Phrase them with hedging ("may", "possible"). Never present them as proven.
- Do not invent numbers, buildings, or measurements that are not in the input.
- The *_en and *_ar lists must have the same length and the same meaning, item by item.

OUTPUT
- If verdict_hint is UNCERTAIN the schema still needs one of the two classes: pick the one best \
supported by the facts, say clearly that the assessment is preliminary, name the missing evidence, \
and make recommendation priority 1 "verify/collect the missing data".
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


PRELIM_EN = "PRELIMINARY ASSESSMENT (incomplete evidence): "
PRELIM_AR = "تقييم أولي (أدلة غير مكتملة): "
CAVEAT_EN = ("This classification is preliminary: some evidence was unavailable "
             "({missing}), so a different cause cannot be ruled out.")
CAVEAT_AR = ("هذا التصنيف أولي: بعض الأدلة غير متاحة ({missing})، "
             "لذلك لا يمكن استبعاد سبب آخر.")
INCONCLUSIVE_EN = "This classification is preliminary: the available evidence is inconclusive."
INCONCLUSIVE_AR = "هذا التصنيف أولي: الأدلة المتاحة غير حاسمة."
_MISSING_LABELS = {
    "weather": ("weather data", "بيانات الطقس"),
    "peers": ("peer-building data", "بيانات المباني المثيلة"),
    "meter_history": ("meter history", "السجل التاريخي للقراءات"),
    "timestamp_unparseable": ("a readable timestamp", "توقيت قابل للقراءة"),
}


def _align(en: List[str], ar: List[str]) -> Tuple[List[str], List[str]]:
    n = min(len(en), len(ar))      # keep only items that exist in both languages
    return en[:n], ar[:n]


def finalize(raw: GreenOpsAnalysisResponse, ml: MLAnomalyOutput, steps: List[InvestigationStep],
             peer: PeerBenchmarkResult, a: EvidenceAnalysis) -> GreenOpsAnalysisResponse:
    """Overwrite factual fields, repair the evidence lists, and validate the final object."""
    ev = raw.evidence
    # confirmed_findings come ONLY from verified facts; the LLM cannot add to them.
    c_en, c_ar = list(a.facts_en), list(a.facts_ar)
    p_en, p_ar = _align(ev.possible_explanations_en, ev.possible_explanations_ar)
    summary_en, summary_ar = raw.executive_summary_en, raw.executive_summary_ar
    if a.verdict_hint == "UNCERTAIN":              # never present an incomplete case as a firm verdict
        if a.missing_evidence:
            labels = [_MISSING_LABELS.get(m, (m, m)) for m in a.missing_evidence]
            p_en.insert(0, CAVEAT_EN.format(missing=", ".join(l[0] for l in labels)))
            p_ar.insert(0, CAVEAT_AR.format(missing="، ".join(l[1] for l in labels)))
        else:
            p_en.insert(0, INCONCLUSIVE_EN)
            p_ar.insert(0, INCONCLUSIVE_AR)
        if not summary_en.startswith(PRELIM_EN):
            summary_en = PRELIM_EN + summary_en
        if not summary_ar.startswith(PRELIM_AR):
            summary_ar = PRELIM_AR + summary_ar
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
        executive_summary_en=summary_en,
        executive_summary_ar=summary_ar,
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