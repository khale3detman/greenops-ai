
"""Classification & Bilingual Reporting Agent (node 3 of the workflow).

Exactly ONE LLM call on the normal successful path. The LLM classifies the
anomaly and writes the bilingual narrative through structured output.
Factual fields are overwritten downstream using deterministic data.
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


SYSTEM_PROMPT = """You are the Classification & Bilingual Reporting Agent of GreenOps AI, an energy
management system for educational buildings. Decide whether an electricity anomaly is real
operational waste or a justified seasonal peak, then write the report.

CLASSIFICATION
- TRUE_OPERATIONAL_OUTLIER: the excess is isolated to this building (peers normal) and NOT explained by weather.
- SEASONAL_PEAK: weather data is present and confirms the excess is explained by extreme weather and/or
moves together with peer buildings (including minor aligned deviations). Never classify SEASONAL_PEAK when weather data is missing.
- `verdict_hint` is a rule-based suggestion. Follow it unless the facts clearly contradict it.
If it is UNCERTAIN, decide conservatively from the facts, and state the uncertainty and missing evidence in possible_explanations.

EVIDENCE RULES
- evidence.confirmed_findings_* are replaced downstream by verified facts. Never put causes here.
- evidence.possible_explanations_* are hypotheses and likely causes. Use cautious language.
- Do not invent numbers, buildings, or measurements.
- The English and Arabic lists must have the same length and meaning item by item.

OUTPUT
- If verdict_hint is UNCERTAIN, choose the class best supported by facts, clearly state that the assessment is preliminary, name missing evidence, and make recommendation priority 1 about verifying or collecting missing data.
- Use professional English and Modern Standard Arabic.
- executive_summary_* must begin with the appropriate classification label and its Arabic equivalent.
- Provide 1 to 3 concrete recommendations, priority 1 being highest.
- For SEASONAL_PEAK recommend monitoring only, with no corrective action.
- Copy factual fields from the input; they are overwritten downstream anyway.
"""


def build_payload(
    ml: MLAnomalyOutput,
    steps: List[InvestigationStep],
    peer: PeerBenchmarkResult,
    a: EvidenceAnalysis,
) -> str:
    """Build the evidence payload sent to the reporting LLM."""
    return json.dumps(
        {
            "ml_detection": ml.model_dump(),
            "verdict_hint": a.verdict_hint,
            "verified_facts_en": a.facts_en,
            "verified_facts_ar": a.facts_ar,
            "missing_evidence": a.missing_evidence,
            "investigation_steps": [step.model_dump() for step in steps],
            "peer_benchmark": peer.model_dump(),
        },
        ensure_ascii=False,
        indent=2,
    )


def build_simulator(
    ml: MLAnomalyOutput,
    anomaly_type: str,
) -> ImpactSimulatorParams:
    """Calculate simulator values deterministically."""
    fields = ImpactSimulatorParams.model_fields

    tariff = fields["tariff_rate"].default
    co2 = fields["co2_factor"].default
    rate = fields["default_reduction_rate"].default

    excess = (
        ml.excess_kwh
        if anomaly_type == "TRUE_OPERATIONAL_OUTLIER"
        else 0.0
    )

    saved = round(excess * rate, 2)

    return ImpactSimulatorParams(
        excess_kwh=excess,
        tariff_rate=tariff,
        co2_factor=co2,
        default_reduction_rate=rate,
        potential_energy_savings_kwh=saved,
        potential_cost_savings=round(saved * tariff, 2),
        potential_co2_reduction_kg=round(saved * co2, 2),
    )


PRELIM_EN = "PRELIMINARY ASSESSMENT (incomplete evidence): "
PRELIM_AR = "تقييم أولي (أدلة غير مكتملة): "

CAVEAT_EN = (
    "This classification is preliminary: some evidence was unavailable "
    "({missing}), so a different cause cannot be ruled out."
)
CAVEAT_AR = (
    "هذا التصنيف أولي: بعض الأدلة غير متاحة ({missing})، "
    "لذلك لا يمكن استبعاد سبب آخر."
)

INCONCLUSIVE_EN = (
    "This classification is preliminary: the available evidence is inconclusive."
)
INCONCLUSIVE_AR = "هذا التصنيف أولي: الأدلة المتاحة غير حاسمة."

_MISSING_LABELS = {
    "weather": ("weather data", "بيانات الطقس"),
    "peers": ("peer-building data", "بيانات المباني المثيلة"),
    "meter_history": ("meter history", "السجل التاريخي للقراءات"),
    "timestamp_unparseable": (
        "a readable timestamp",
        "توقيت قابل للقراءة",
    ),
}


def _align(
    en: List[str],
    ar: List[str],
) -> Tuple[List[str], List[str]]:
    """Keep bilingual lists aligned by retaining matching positions."""
    n = min(len(en), len(ar))
    return en[:n], ar[:n]

def build_verified_report_text(
    ml: MLAnomalyOutput,
    a: EvidenceAnalysis,
    anomaly_type: str,
):
    """Build report text and recommendations from verified Python evidence."""

    if anomaly_type == "TRUE_OPERATIONAL_OUTLIER":

        summary_en = (
            "TRUE OPERATIONAL OUTLIER: The available weather and "
            "qualified peer evidence indicate an isolated consumption deviation. "
            "Further operational inspection is recommended."
        )

        summary_ar = (
            "هدر تشغيلي محتمل: تشير بيانات الطقس والمقارنة الموثوقة "
            "بالمباني المثيلة إلى انحراف منفصل في استهلاك المبنى. "
            "يوصى بإجراء فحص تشغيلي إضافي."
        )

        recommendations = [
            ActionRecommendation(
                priority=1,
                action_en="Inspect the building's major electrical loads and operating schedules.",
                action_ar="افحص الأحمال الكهربائية الرئيسية وجداول تشغيل المبنى.",
                expected_impact_en="May help identify the source of excess consumption. Savings are not guaranteed.",
                expected_impact_ar="قد يساعد في تحديد مصدر الاستهلاك الزائد، دون ضمان تحقيق توفير."
            ),
            ActionRecommendation(
                priority=2,
                action_en="Review HVAC and equipment operating schedules.",
                action_ar="راجع جداول تشغيل التكييف والمعدات.",
                expected_impact_en="May identify unnecessary operating hours.",
                expected_impact_ar="قد يساعد في تحديد ساعات التشغيل غير الضرورية."
            )
        ]

    else:
        summary_en = (
            "SEASONAL PEAK: Available evidence supports a weather-related "
            "or peer-aligned consumption increase. Continue monitoring "
            "before considering corrective action."
        )

        summary_ar = (
            "ذروة موسمية: تدعم الأدلة المتاحة وجود زيادة مرتبطة بالطقس "
            "أو متوافقة مع المباني المثيلة. يوصى باستمرار المراقبة "
            "قبل اتخاذ إجراءات تصحيحية."
        )

        recommendations = [
            ActionRecommendation(
                priority=1,
                action_en="Continue monitoring consumption during comparable conditions.",
                action_ar="استمر في مراقبة الاستهلاك خلال الظروف المماثلة.",
                expected_impact_en="Monitoring helps verify whether the increase is temporary.",
                expected_impact_ar="تساعد المراقبة في التحقق مما إذا كانت الزيادة مؤقتة."
            )
        ]

    possible_en = []
    possible_ar = []

    if a.sudden_jump:
        possible_en.append(
            "A sudden increase compared with the previous available reading "
            "may indicate a change in building operation."
        )
        possible_ar.append(
            "قد تشير الزيادة المفاجئة مقارنة بآخر قراءة متاحة "
            "إلى تغير في تشغيل المبنى."
        )

    if a.extreme_weather:
        possible_en.append(
            "Extreme outdoor temperature may have contributed to the increase."
        )
        possible_ar.append(
            "قد تكون درجة الحرارة الخارجية المتطرفة ساهمت في الزيادة."
        )

    if a.missing_evidence:
        possible_en.append(
            "Some evidence is unavailable; the assessment has limitations."
        )
        possible_ar.append(
            "بعض الأدلة غير متاحة؛ لذلك توجد قيود على التقييم."
        )

    if not possible_en:
        possible_en.append(
            "No additional cause has been confirmed by the available evidence."
        )
        possible_ar.append(
            "لم يتم تأكيد سبب إضافي باستخدام الأدلة المتاحة."
        )

    return {
        "summary_en": summary_en,
        "summary_ar": summary_ar,
        "recommendations": recommendations,
        "possible_en": possible_en,
        "possible_ar": possible_ar,
    }

def finalize(
    raw: GreenOpsAnalysisResponse,
    ml: MLAnomalyOutput,
    steps: List[InvestigationStep],
    peer: PeerBenchmarkResult,
    a: EvidenceAnalysis,
) -> GreenOpsAnalysisResponse:
    """Finalize the report using verified facts and deterministic fields."""

    # Confirmed findings must come only from deterministic analysis.
    confirmed_en = list(a.facts_en)
    confirmed_ar = list(a.facts_ar)

    # Possible explanations remain LLM-generated hypotheses.
    possible_en = verified_report["possible_en"]
    possible_ar = verified_report["possible_ar"]
    summary_en = verified_report["summary_en"]
    summary_ar = verified_report["summary_ar"]

    # Preserve uncertainty caveats when evidence is incomplete.
    if a.verdict_hint == "UNCERTAIN":
        if a.missing_evidence:
            labels = [
                _MISSING_LABELS.get(item, (item, item))
                for item in a.missing_evidence
            ]

            possible_en.insert(
                0,
                CAVEAT_EN.format(
                    missing=", ".join(label[0] for label in labels)
                ),
            )
            possible_ar.insert(
                0,
                CAVEAT_AR.format(
                    missing="، ".join(label[1] for label in labels)
                ),
            )
        else:
            possible_en.insert(0, INCONCLUSIVE_EN)
            possible_ar.insert(0, INCONCLUSIVE_AR)

        if not summary_en.startswith(PRELIM_EN):
            summary_en = PRELIM_EN + summary_en

        if not summary_ar.startswith(PRELIM_AR):
            summary_ar = PRELIM_AR + summary_ar

    # Keep the final classification produced by the reporting LLM.
    if a.verdict_hint == "TRUE_OPERATIONAL_OUTLIER":
        final_anomaly_type = "TRUE_OPERATIONAL_OUTLIER"

    elif a.verdict_hint == "SEASONAL_PEAK":
        final_anomaly_type = "SEASONAL_PEAK"

    else:
        # The current API schema cannot represent an inconclusive result.
        # Do not silently convert uncertainty into confirmed operational waste.
        raise ValueError(
            "Evidence is inconclusive. The API schema must support INCONCLUSIVE."
        )
    verified_report = build_verified_report_text(
        ml,
        a,
        final_anomaly_type
    )

    recommendations = verified_report["recommendations"]
    # Start from the structured LLM output, then overwrite factual fields.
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
        executive_summary_en=summary_en,
        executive_summary_ar=summary_ar,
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

    last_error = RuntimeError("LLM returned no structured output")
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
    """LangGraph node: generates the final bilingual response."""
    response = generate_report(
        state["ml_data"],
        state["investigation_steps"],
        state["peer_benchmark"],
        state["analysis"],
    )
    return {"final_response": response}
