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





def finalize(
    raw: GreenOpsAnalysisResponse,
    ml: MLAnomalyOutput,
    steps: List[InvestigationStep],
    peer: PeerBenchmarkResult,
    a: EvidenceAnalysis,
) -> GreenOpsAnalysisResponse:
    """Finalize the report using deterministic facts and LLM classification."""

    # Confirmed findings must come from deterministic Python analysis.
    confirmed_en = list(a.facts_en)
    confirmed_ar = list(a.facts_ar)

    # Possible explanations remain LLM-generated hypotheses.
    possible_en, possible_ar = _align(
        raw.evidence.possible_explanations_en,
        raw.evidence.possible_explanations_ar,
    )

    # The LLM makes the final classification after reviewing verified evidence.
    final_anomaly_type = raw.anomaly_type

    # Sort recommendations: priority 1 is the highest.
    recommendations: List[ActionRecommendation] = sorted(
        raw.recommendations,
        key=lambda item: item.priority,
    )

    data = raw.model_dump()

    data.update(
        scenario_id=f"custom_{ml.building_id}_{ml.timestamp}",
        from_cache=False,
        anomaly_type=final_anomaly_type,
        ml_detection=ml.model_dump(),
        investigation_steps=[
            step.model_dump() for step in steps
        ],
        peer_benchmark=peer.model_dump(),
        evidence=EvidenceReport(
            confirmed_findings_en=confirmed_en,
            confirmed_findings_ar=confirmed_ar,
            possible_explanations_en=possible_en,
            possible_explanations_ar=possible_ar,
        ).model_dump(),
        recommendations=[
            item.model_dump() for item in recommendations
        ],
        simulator_params=build_simulator(
            ml,
            final_anomaly_type,
        ).model_dump(),
    )

    return GreenOpsAnalysisResponse.model_validate(data)


def generate_report(
    ml: MLAnomalyOutput,
    steps: List[InvestigationStep],
    peer: PeerBenchmarkResult,
    a: EvidenceAnalysis,
    llm=None,
) -> GreenOpsAnalysisResponse:
    """Generate one structured report with controlled retries."""

    llm = llm or config.get_llm()
    structured = llm.with_structured_output(GreenOpsAnalysisResponse)

    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", build_payload(ml, steps, peer, a)),
    ]

    last_error = RuntimeError(
        "LLM returned no structured output"
    )

    raw = None

    for attempt in range(1, config.LLM_MAX_ATTEMPTS + 1):
        try:
            candidate = structured.invoke(messages)

            if candidate is None:
                raise ValueError("Structured output was empty")

            if not isinstance(candidate, GreenOpsAnalysisResponse):
                candidate = GreenOpsAnalysisResponse.model_validate(
                    candidate
                )

            raw = candidate
            break

        except Exception as exc:
            last_error = exc

            logger.warning(
                "Report generation attempt %d/%d failed: %s",
                attempt,
                config.LLM_MAX_ATTEMPTS,
                exc,
            )

    if raw is None:
        logger.error(
            "Report generation failed after %d attempts",
            config.LLM_MAX_ATTEMPTS,
        )
        raise last_error

    # Finalization is deterministic; do not retry it as an LLM request.
    return finalize(raw, ml, steps, peer, a)



def reporting_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: reads the facts and steps, writes `final_response`."""
    response = generate_report(
        state["ml_data"], state["investigation_steps"], state["peer_benchmark"], state["analysis"])
    return {"final_response": response}