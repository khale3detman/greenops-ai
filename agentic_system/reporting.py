"""Guarded bilingual reporting. Python owns decisions; Gemini may select only approved hypotheses."""
import json
import logging
from shared.schemas import (
    ActionRecommendation,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    ReportingDraft,
)
from . import config
from .output_validation import validate_final_response

logger = logging.getLogger("greenops_agents")

SYSTEM_PROMPT = """You are GreenOps AI's bilingual report writer.
You do NOT classify anomalies, calculate savings, write recommendations, or invent causes.
Python supplies an allowlist of possible explanations in English and Arabic.
Return only items copied EXACTLY from those allowlists, preserving the English/Arabic pair order.
Do not paraphrase, add details, measurements, dates, buildings, percentages, or causes.
If no supplied explanation applies, return empty lists. Possible explanations are hypotheses, never confirmed findings."""


def build_payload(ml, steps, peer, a, allowed_en=None, allowed_ar=None):
    return json.dumps({
        "python_approved_classification": a.verdict_hint,
        "ml_detection": ml.model_dump(),
        "verified_facts_en": a.facts_en,
        "verified_facts_ar": a.facts_ar,
        "missing_evidence": a.missing_evidence,
        "investigation_steps": [x.model_dump() for x in steps],
        "peer_benchmark": peer.model_dump(),
        "allowed_explanations_en": allowed_en or [],
        "allowed_explanations_ar": allowed_ar or [],
    }, ensure_ascii=False, indent=2)


def build_simulator(ml, anomaly_type: str) -> ImpactSimulatorParams:
    fields = ImpactSimulatorParams.model_fields
    tariff = fields["tariff_rate"].default
    co2 = fields["co2_factor"].default
    rate = fields["default_reduction_rate"].default
    excess = max(0.0, float(ml.excess_kwh)) if anomaly_type == "TRUE_OPERATIONAL_OUTLIER" else 0.0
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


def _python_report(a, verdict):
    if verdict == "TRUE_OPERATIONAL_OUTLIER":
        en = "TRUE OPERATIONAL OUTLIER: Evidence supports an isolated operational deviation. Inspect relevant loads and operating schedules; savings are not guaranteed."
        ar = "انحراف تشغيلي محتمل: تدعم الأدلة وجود انحراف منفصل في استهلاك المبنى. يُوصى بفحص الأحمال وجداول التشغيل، دون ضمان تحقيق وفر."
        recs = [ActionRecommendation(priority=1, action_en="Inspect major electrical loads and operating schedules.", action_ar="افحص الأحمال الكهربائية الرئيسية وجداول التشغيل.", expected_impact_en="May help identify the source; savings are not guaranteed.", expected_impact_ar="قد يساعد في تحديد المصدر، دون ضمان تحقيق توفير.")]
    elif verdict == "SEASONAL_PEAK":
        en = "SEASONAL PEAK: Available evidence supports a weather-related or peer-aligned increase. Continue monitoring before considering corrective action."
        ar = "ذروة موسمية: تدعم الأدلة المتاحة زيادة مرتبطة بالطقس أو متوافقة مع المباني المثيلة. استمر في المراقبة قبل التفكير في إجراء تصحيحي."
        recs = [ActionRecommendation(priority=1, action_en="Monitor consumption under comparable conditions.", action_ar="راقب الاستهلاك في ظروف مماثلة.", expected_impact_en="Monitoring helps determine whether the increase persists.", expected_impact_ar="تساعد المراقبة في تحديد ما إذا كانت الزيادة مستمرة.")]
    else:
        en = "PRELIMINARY ASSESSMENT (incomplete or inconclusive evidence): The available information is insufficient for a reliable classification. Collect or verify the missing evidence before operational intervention."
        ar = "تقييم أولي (أدلة غير مكتملة أو غير حاسمة): المعلومات المتاحة لا تكفي لتصنيف موثوق. اجمع الأدلة الناقصة أو تحقق منها قبل اتخاذ تدخل تشغيلي."
        recs = [ActionRecommendation(priority=1, action_en="Collect and verify the missing evidence before making an operational decision.", action_ar="اجمع الأدلة الناقصة وتحقق منها قبل اتخاذ قرار تشغيلي.", expected_impact_en="Improves the basis for a later assessment; no savings are claimed.", expected_impact_ar="يحسن أساس التقييم اللاحق، دون ادعاء تحقيق توفير.")]

    possible_en, possible_ar = [], []
    if a.extreme_weather:
        possible_en.append("Extreme outdoor temperature may have contributed to the consumption increase.")
        possible_ar.append("قد تكون درجة الحرارة الخارجية المتطرفة ساهمت في زيادة الاستهلاك.")
    if a.sudden_jump:
        possible_en.append("The change from the previous available reading may indicate a change in operation.")
        possible_ar.append("قد يشير التغير مقارنة بالقراءة السابقة المتاحة إلى تغير في التشغيل.")
    if a.missing_evidence or verdict == "UNCERTAIN":
        possible_en.append("Missing or inconclusive evidence limits the assessment.")
        possible_ar.append("نقص الأدلة أو عدم حسمها يحد من دقة التقييم.")
    if not possible_en:
        possible_en.append("No additional cause has been confirmed by the available evidence.")
        possible_ar.append("لم يتم تأكيد سبب إضافي باستخدام الأدلة المتاحة.")
    return en, ar, recs, possible_en, possible_ar


def _approved_pairs(draft, allowed_en, allowed_ar):
    """Accept exact Python-approved bilingual pairs only; reject free-form LLM claims."""
    approved = set(zip(allowed_en, allowed_ar))
    selected = []
    for en, ar in zip(draft.possible_explanations_en or [], draft.possible_explanations_ar or []):
        pair = (en.strip(), ar.strip()) if isinstance(en, str) and isinstance(ar, str) else None
        if pair in approved and pair not in selected:
            selected.append(pair)
        if len(selected) == 3:
            break
    if not selected:
        selected = list(zip(allowed_en, allowed_ar))
    return [x[0] for x in selected], [x[1] for x in selected]


def finalize(draft, ml, steps, peer, a):
    verdict = a.verdict_hint  # Python is the only authority for classification.
    summary_en, summary_ar, recommendations, fallback_en, fallback_ar = _python_report(a, verdict)
    exp_en, exp_ar = _approved_pairs(draft, fallback_en, fallback_ar)
    response = GreenOpsAnalysisResponse(
        scenario_id=f"custom_{ml.building_id}_{ml.timestamp}",
        from_cache=False,
        anomaly_type=verdict,
        ml_detection=ml,
        investigation_steps=steps,
        peer_benchmark=peer,
        evidence=EvidenceReport(
            confirmed_findings_en=list(a.facts_en),
            confirmed_findings_ar=list(a.facts_ar),
            possible_explanations_en=exp_en,
            possible_explanations_ar=exp_ar,
        ),
        executive_summary_en=summary_en,
        executive_summary_ar=summary_ar,
        recommendations=recommendations,
        simulator_params=build_simulator(ml, verdict),
    )
    return validate_final_response(response, verdict)


def generate_report(ml, steps, peer, a, llm=None):
    """Use Gemini when available; always retain a deterministic Python fallback."""
    _, _, _, allowed_en, allowed_ar = _python_report(a, a.verdict_hint)
    draft = ReportingDraft()
    try:
        active_llm = llm if llm is not None else config.get_llm()
        structured = active_llm.with_structured_output(ReportingDraft)
        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", build_payload(ml, steps, peer, a, allowed_en, allowed_ar)),
        ]
        for attempt in range(1, config.LLM_MAX_ATTEMPTS + 1):
            try:
                candidate = structured.invoke(messages)
                draft = candidate if isinstance(candidate, ReportingDraft) else ReportingDraft.model_validate(candidate)
                break
            except Exception as exc:
                logger.warning("Report generation attempt %d/%d failed: %s", attempt, config.LLM_MAX_ATTEMPTS, exc)
    except Exception as exc:
        logger.warning("LLM unavailable; using deterministic Python report: %s", exc)
    try:
        return finalize(draft, ml, steps, peer, a)
    except Exception as exc:
        logger.exception("LLM draft could not be finalized; using Python-only report: %s", exc)
        return finalize(ReportingDraft(), ml, steps, peer, a)


def reporting_node(state):
    response = generate_report(
        state["ml_data"], state["investigation_steps"],
        state["peer_benchmark"], state["analysis"],
    )
    return {"final_response": response}
