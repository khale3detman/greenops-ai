"""Guarded Reporting Agent (node 5 of the workflow).

Exactly ONE LLM call on the normal successful path - and the LLM has no authority
over decisions. It receives the Python-approved classification as final and writes
only narrative: a summary body, hypotheses (each tied to evidence) and extra
recommendations. Python then:

  * prefixes the mandatory classification label itself,
  * replaces `confirmed_findings` with the verified facts,
  * runs every LLM-written item through `guardrails.check_pair`, replacing anything
    unsupported, overconfident, off-classification or bilingually inconsistent with
    deterministic text (no re-prompting, so no extra LLM calls),
  * overwrites every factual field.
"""

import json
import logging
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field

from shared.schemas import (
    ActionRecommendation,
    EvidenceQuality,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    InvestigationStep,
    MLAnomalyOutput,
    PeerBenchmarkResult,
)

from . import config
from .analysis import EvidenceAnalysis
from .decision import OUTLIER, SEASONAL, UNCERTAIN
from .guardrails import (
    LABELS,
    PRELIM_AR,
    PRELIM_EN,
    GuardContext,
    build_context,
    check_pair,
    clean_refs,
    source_suffix,
    validate_response,
)
from .state import GreenOpsState
from .validation import describe_quality, CONFLICT_TEXT

logger = logging.getLogger("greenops_agents")

MAX_EXPLANATIONS = 5
MAX_LLM_RECOMMENDATIONS = 2
MAX_SUMMARY_BODY_CHARS = 700


# ----------------------------------------------------------------------------
# What the LLM is allowed to produce (note: no classification field)
# ----------------------------------------------------------------------------
class ExplanationDraft(BaseModel):
    text_en: str
    text_ar: str
    evidence_refs: List[str] = Field(
        default_factory=list,
        description="Evidence categories this hypothesis relies on, from available_evidence_sources.",
    )


class RecommendationDraft(BaseModel):
    action_en: str
    action_ar: str
    expected_impact_en: str
    expected_impact_ar: str
    evidence_refs: List[str] = Field(default_factory=list)


class ReportNarrative(BaseModel):
    summary_en: str = Field(..., description="1-3 sentences, no classification label")
    summary_ar: str = Field(..., description="Same meaning as summary_en")
    possible_explanations: List[ExplanationDraft] = Field(default_factory=list)
    recommendations: List[RecommendationDraft] = Field(default_factory=list)


SYSTEM_PROMPT = """You are the Reporting Agent of GreenOps AI, an energy management system for educational
buildings. A deterministic engine has ALREADY investigated an electricity anomaly and made the final
classification. Your job is only to explain it in clear English and Modern Standard Arabic.

THE CLASSIFICATION IS FINAL
- `final_classification` was decided by verified rules (see `decision_rule` and `decision_reasons_*`).
  You cannot change it and must not argue with it. Do not write the classification label yourself:
  it is added automatically. Do not name the classes (no "seasonal peak", "operational outlier",
  "operational waste", "false alarm") in your text.
- If final_classification is UNCERTAIN, say plainly that no reliable conclusion was possible and why
  (use `missing_evidence` and `validation_warnings_*`). Never describe an uncertain case as a confirmed anomaly.

WHAT TO WRITE
- summary_en / summary_ar: 1-3 sentences explaining what the verified facts show. Same meaning in both languages.
- possible_explanations: hedged hypotheses ("may", "could", "possibly"), at most 4. Each needs bilingual
  text and `evidence_refs`: the categories from `available_evidence_sources` that support it. A hypothesis
  with no supporting evidence is allowed only if the classification is not UNCERTAIN, and it will be labelled
  as unsupported. Never present a hypothesis as a fact. Never state a cause as certain.
- recommendations: at most 2 EXTRA recommendations (a first one is added automatically), each with
  `evidence_refs`. They must fit the classification:
    * TRUE_OPERATIONAL_OUTLIER: inspection / investigation of the building.
    * SEASONAL_PEAK: monitoring only. No corrective actions.
    * UNCERTAIN: collecting or verifying evidence only. No operational interventions.
  `expected_impact_*` must be qualitative.

NUMBERS AND CLAIMS
- Use only numbers that appear in `verified_facts_*` or `ml_detection`. Do not invent figures, savings,
  costs, emissions, timeframes, buildings or measurements. Do not promise or guarantee outcomes.
- Every item must be bilingual with identical meaning and identical numbers in English and Arabic.
- Items that break these rules are discarded automatically and replaced with standard text.
"""


def build_payload(
    ml: MLAnomalyOutput,
    steps: List[InvestigationStep],
    peer: PeerBenchmarkResult,
    a: EvidenceAnalysis,
) -> str:
    """Build the evidence payload sent to the reporting LLM."""
    v = a.validation
    warn_en, warn_ar = describe_quality(v) if v else ([], [])
    return json.dumps(
        {
            "final_classification": a.classification,
            "classification_is_final": True,
            "decision_rule": a.decision.rule_id if a.decision else None,
            "decision_reasons_en": a.decision.reasons_en if a.decision else [],
            "decision_reasons_ar": a.decision.reasons_ar if a.decision else [],
            "evidence_quality": {
                "completeness": v.completeness, "reliability": v.reliability,
                "consistency": v.consistency, "can_classify": v.can_classify,
            } if v else None,
            "available_evidence_sources": v.available_sources if v else ["ml_detection"],
            "missing_evidence": a.missing_evidence,
            "validation_warnings_en": warn_en,
            "validation_warnings_ar": warn_ar,
            "ml_detection": ml.model_dump(),
            "verified_facts_en": a.facts_en,
            "verified_facts_ar": a.facts_ar,
            "verified_fact_sources": a.fact_sources,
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


CAVEAT_EN = (
    "This classification is preliminary: some evidence was unavailable "
    "({missing}), so a different cause cannot be ruled out."
)
CAVEAT_AR = (
    "هذا التصنيف أولي: بعض الأدلة غير متاحة ({missing})، "
    "لذلك لا يمكن استبعاد سبب آخر."
)
CONFLICT_CAVEAT_EN = "This assessment is preliminary: the evidence sources conflict. {detail}"
CONFLICT_CAVEAT_AR = "هذا التقييم أولي: مصادر الأدلة متعارضة. {detail}"
INCONCLUSIVE_EN = "This classification is preliminary: the available evidence is inconclusive."
INCONCLUSIVE_AR = "هذا التصنيف أولي: الأدلة المتاحة غير حاسمة."

_MISSING_LABELS = {
    "weather": ("weather data", "بيانات الطقس"),
    "peers": ("peer-building data", "بيانات المباني المثيلة"),
    "meter_history": ("meter history", "السجل التاريخي للقراءات"),
    "timestamp_unparseable": ("a readable timestamp", "توقيت قابل للقراءة"),
}

DEFAULT_BODY = {
    OUTLIER: (
        "The available weather and qualified peer evidence indicate an isolated "
        "consumption deviation. Further operational inspection is recommended.",
        "تشير بيانات الطقس والمقارنة الموثوقة بالمباني المثيلة إلى انحراف منفصل "
        "في استهلاك المبنى. يوصى بإجراء فحص تشغيلي إضافي.",
    ),
    SEASONAL: (
        "Available evidence supports a weather-related or peer-aligned consumption "
        "increase. Continue monitoring before considering corrective action.",
        "تدعم الأدلة المتاحة وجود زيادة مرتبطة بالطقس أو متوافقة مع المباني المثيلة. "
        "يوصى باستمرار المراقبة قبل اتخاذ إجراءات تصحيحية.",
    ),
    UNCERTAIN: (
        "No reliable classification could be made from the available evidence. "
        "Verify the missing or conflicting evidence before taking operational action.",
        "تعذر التوصل إلى تصنيف موثوق من الأدلة المتاحة. "
        "يرجى التحقق من الأدلة الناقصة أو المتعارضة قبل اتخاذ أي إجراء تشغيلي.",
    ),
}


def _missing_text(a: EvidenceAnalysis) -> Tuple[str, str]:
    labels = [_MISSING_LABELS.get(item, (item, item)) for item in a.missing_evidence]
    return ", ".join(x[0] for x in labels), "\u060c ".join(x[1] for x in labels)


def build_verified_report_text(ml: MLAnomalyOutput, a: EvidenceAnalysis, anomaly_type: str):
    """Deterministic fallback text. Always safe, complete and consistent with the decision."""
    if anomaly_type == OUTLIER:
        recommendations = [
            ActionRecommendation(
                priority=1,
                action_en="Inspect the building's major electrical loads and operating schedules.",
                action_ar="افحص الأحمال الكهربائية الرئيسية وجداول تشغيل المبنى.",
                expected_impact_en="May help identify the source of excess consumption. Savings are not guaranteed.",
                expected_impact_ar="قد يساعد في تحديد مصدر الاستهلاك الزائد، دون ضمان تحقيق توفير.",
            ),
            ActionRecommendation(
                priority=2,
                action_en="Review HVAC and equipment operating schedules.",
                action_ar="راجع جداول تشغيل التكييف والمعدات.",
                expected_impact_en="May identify unnecessary operating hours.",
                expected_impact_ar="قد يساعد في تحديد ساعات التشغيل غير الضرورية.",
            ),
        ]
    elif anomaly_type == SEASONAL:
        recommendations = [
            ActionRecommendation(
                priority=1,
                action_en="Continue monitoring consumption during comparable conditions.",
                action_ar="استمر في مراقبة الاستهلاك خلال الظروف المماثلة.",
                expected_impact_en="Monitoring helps verify whether the increase is temporary.",
                expected_impact_ar="تساعد المراقبة في التحقق مما إذا كانت الزيادة مؤقتة.",
            )
        ]
    else:
        if a.missing_evidence:
            what_en, what_ar = _missing_text(a)
            primary_en = f"Verify and complete the missing evidence ({what_en}) before taking any operational action."
            primary_ar = f"تحقق من الأدلة الناقصة واستكملها ({what_ar}) قبل اتخاذ أي إجراء تشغيلي."
        else:
            primary_en = "Re-check the conflicting evidence sources (weather, peer comparison, history) before taking any operational action."
            primary_ar = "أعد فحص مصادر الأدلة المتعارضة (الطقس والمقارنة بالمباني المثيلة والسجل التاريخي) قبل اتخاذ أي إجراء تشغيلي."
        recommendations = [
            ActionRecommendation(
                priority=1, action_en=primary_en, action_ar=primary_ar,
                expected_impact_en="Allows a reliable classification once the evidence is available.",
                expected_impact_ar="يتيح الوصول إلى تصنيف موثوق عند توفر الأدلة.",
            ),
            ActionRecommendation(
                priority=2,
                action_en="Re-run the analysis when the missing or corrected data becomes available.",
                action_ar="أعد تشغيل التحليل عند توفر البيانات الناقصة أو المصححة.",
                expected_impact_en="Replaces this preliminary assessment with an evidence-based one.",
                expected_impact_ar="يستبدل هذا التقييم الأولي بتقييم قائم على الأدلة.",
            ),
        ]

    # Hypotheses: (en, ar, evidence categories)
    possible: List[Tuple[str, str, List[str]]] = []
    if a.sudden_jump:
        possible.append((
            "A sudden increase compared with the previous available reading may indicate a change in building operation.",
            "قد تشير الزيادة المفاجئة مقارنة بآخر قراءة متاحة إلى تغير في تشغيل المبنى.",
            ["meter_history"]))
    if a.extreme_weather:
        possible.append((
            "Extreme outdoor temperature may have contributed to the increase.",
            "قد تكون درجة الحرارة الخارجية المتطرفة ساهمت في الزيادة.",
            ["weather"]))
    if a.missing_evidence and anomaly_type != UNCERTAIN:
        possible.append((
            "Some evidence is unavailable; the assessment has limitations.",
            "بعض الأدلة غير متاحة؛ لذلك توجد قيود على التقييم.", []))
    if not possible and anomaly_type != UNCERTAIN:
        possible.append((
            "No additional cause has been confirmed by the available evidence.",
            "لم يتم تأكيد سبب إضافي باستخدام الأدلة المتاحة.", []))
    return {"recommendations": recommendations, "possible": possible}


def _caveats(a: EvidenceAnalysis) -> List[Tuple[str, str, List[str]]]:
    """Limitations that accompany every UNCERTAIN report (limitations, not hypotheses)."""
    v = a.validation
    items: List[Tuple[str, str, List[str]]] = []
    if a.missing_evidence:
        en, ar = _missing_text(a)
        items.append((CAVEAT_EN.format(missing=en), CAVEAT_AR.format(missing=ar), []))
    if v and v.conflicts:
        detail_en = " ".join(CONFLICT_TEXT[c][0] for c in v.conflicts if c in CONFLICT_TEXT)
        detail_ar = " ".join(CONFLICT_TEXT[c][1] for c in v.conflicts if c in CONFLICT_TEXT)
        items.append((CONFLICT_CAVEAT_EN.format(detail=detail_en), CONFLICT_CAVEAT_AR.format(detail=detail_ar), []))
    if not items:
        items.append((INCONCLUSIVE_EN, INCONCLUSIVE_AR, []))
    return items


def _strip_label(text: str, candidates: Tuple[str, ...]) -> str:
    text = text.strip()
    for label in candidates:
        if text.startswith(label.strip()):
            text = text[len(label.strip()):].lstrip(" :-\u060c")
    return text


def _guard_summary(narrative: Optional[ReportNarrative], ctx: GuardContext, rejected: List[str]) -> Tuple[str, str]:
    body_en, body_ar = DEFAULT_BODY[ctx.classification]
    if narrative is not None:
        labels_en = (PRELIM_EN, "UNCERTAIN", *(l[0] for l in LABELS.values()))
        labels_ar = (PRELIM_AR, *(l[1] for l in LABELS.values()))
        en = _strip_label(narrative.summary_en, labels_en)
        ar = _strip_label(narrative.summary_ar, labels_ar)
        reason = check_pair(en, ar, ctx, "summary")
        if not reason and len(en) > MAX_SUMMARY_BODY_CHARS:
            reason = "summary_too_long"
        if reason:
            rejected.append(f"summary:{reason}")
        else:
            body_en, body_ar = en, ar
    return body_en, body_ar


def _guard_explanations(narrative, ctx, a, rejected) -> Tuple[List[str], List[str], List[List[str]]]:
    en: List[str] = []
    ar: List[str] = []
    src: List[List[str]] = []
    if ctx.classification == UNCERTAIN:
        for e, r, s in _caveats(a):
            en.append(e); ar.append(r); src.append(s)

    accepted = 0
    for i, draft in enumerate(narrative.possible_explanations if narrative else []):
        reason = check_pair(draft.text_en, draft.text_ar, ctx, "explanation")
        refs = clean_refs(draft.evidence_refs, ctx)
        if not reason and ctx.classification == UNCERTAIN and not refs:
            reason = "speculation_without_evidence_in_uncertain_case"
        if reason:
            rejected.append(f"explanation[{i}]:{reason}")
            continue
        if len(en) >= MAX_EXPLANATIONS:
            break
        suffix_en, suffix_ar = source_suffix(refs)
        en.append(draft.text_en.strip() + suffix_en)
        ar.append(draft.text_ar.strip() + suffix_ar)
        src.append(refs)
        accepted += 1

    if accepted == 0:
        for e, r, s in build_verified_report_text(None, a, ctx.classification)["possible"]:
            en.append(e); ar.append(r); src.append(s)
    return en, ar, src


def _guard_recommendations(narrative, ctx, base, rejected) -> List[ActionRecommendation]:
    recs = [base[0]]
    accepted: List[RecommendationDraft] = []
    for i, draft in enumerate(narrative.recommendations if narrative else []):
        if len(accepted) >= MAX_LLM_RECOMMENDATIONS:
            break
        if not all(x.strip() for x in (draft.action_en, draft.action_ar, draft.expected_impact_en, draft.expected_impact_ar)):
            rejected.append(f"recommendation[{i}]:empty_text")
            continue
        reason = check_pair(f"{draft.action_en} {draft.expected_impact_en}",
                            f"{draft.action_ar} {draft.expected_impact_ar}", ctx, "recommendation")
        if not reason and not clean_refs(draft.evidence_refs, ctx):
            reason = "recommendation_without_supporting_evidence"
        if reason:
            rejected.append(f"recommendation[{i}]:{reason}")
            continue
        accepted.append(draft)
    if accepted:
        recs += [ActionRecommendation(priority=1, action_en=d.action_en.strip(), action_ar=d.action_ar.strip(),
                                      expected_impact_en=d.expected_impact_en.strip(),
                                      expected_impact_ar=d.expected_impact_ar.strip()) for d in accepted]
    else:
        recs += base[1:]
    for i, rec in enumerate(recs, start=1):
        rec.priority = i
    return recs


def _evidence_quality(a: EvidenceAnalysis) -> Optional[EvidenceQuality]:
    v = a.validation
    if v is None:
        return None
    warn_en, warn_ar = describe_quality(v)
    return EvidenceQuality(
        completeness=v.completeness, reliability=v.reliability, consistency=v.consistency,
        can_classify=v.can_classify, missing_evidence=list(v.missing_evidence),
        warnings_en=warn_en, warnings_ar=warn_ar,
    )


def finalize(
    narrative: Optional[ReportNarrative],
    ml: MLAnomalyOutput,
    steps: List[InvestigationStep],
    peer: PeerBenchmarkResult,
    a: EvidenceAnalysis,
) -> GreenOpsAnalysisResponse:
    """Assemble the final report. The classification is ALWAYS the Python-approved one.

    `narrative=None` produces a fully deterministic report (used to repair a response
    that failed output validation).
    """
    classification = a.classification
    simulator = build_simulator(ml, classification)
    ctx = build_context(ml, a, simulator)
    rejected: List[str] = []

    body_en, body_ar = _guard_summary(narrative, ctx, rejected)
    if classification == UNCERTAIN:
        summary_en, summary_ar = PRELIM_EN + body_en, PRELIM_AR + body_ar
    else:
        summary_en, summary_ar = LABELS[classification][0] + body_en, LABELS[classification][1] + body_ar

    possible_en, possible_ar, sources = _guard_explanations(narrative, ctx, a, rejected)
    recommendations = _guard_recommendations(
        narrative, ctx, build_verified_report_text(ml, a, classification)["recommendations"], rejected)

    if rejected:
        logger.warning("Reporting guardrails replaced %d LLM item(s): %s", len(rejected), "; ".join(rejected))

    return GreenOpsAnalysisResponse(
        scenario_id=f"custom_{ml.building_id}_{ml.timestamp}",
        from_cache=False,
        anomaly_type=classification,
        decision_rule=a.decision.rule_id if a.decision else None,
        ml_detection=ml,
        investigation_steps=steps,
        peer_benchmark=peer,
        evidence=EvidenceReport(
            confirmed_findings_en=list(a.facts_en),      # verified facts only, never LLM text
            confirmed_findings_ar=list(a.facts_ar),
            possible_explanations_en=possible_en,
            possible_explanations_ar=possible_ar,
            explanation_sources=sources,
        ),
        executive_summary_en=summary_en,
        executive_summary_ar=summary_ar,
        recommendations=recommendations,
        simulator_params=simulator,
        evidence_quality=_evidence_quality(a),
    )


def generate_report(
    ml: MLAnomalyOutput,
    steps: List[InvestigationStep],
    peer: PeerBenchmarkResult,
    a: EvidenceAnalysis,
    llm=None,
) -> GreenOpsAnalysisResponse:
    """Generate one structured narrative with controlled retries, then finalize it."""

    llm = llm or config.get_llm()
    structured = llm.with_structured_output(ReportNarrative)

    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", build_payload(ml, steps, peer, a)),
    ]

    last_error = RuntimeError("LLM returned no structured output")
    narrative = None

    for attempt in range(1, config.LLM_MAX_ATTEMPTS + 1):
        try:
            candidate = structured.invoke(messages)

            if candidate is None:
                raise ValueError("Structured output was empty")

            if not isinstance(candidate, ReportNarrative):
                candidate = ReportNarrative.model_validate(candidate)

            narrative = candidate
            break

        except Exception as exc:
            last_error = exc

            logger.warning(
                "Report generation attempt %d/%d failed: %s",
                attempt,
                config.LLM_MAX_ATTEMPTS,
                exc,
            )

    if narrative is None:
        logger.error(
            "Report generation failed after %d attempts",
            config.LLM_MAX_ATTEMPTS,
        )
        raise last_error

    # Guardrails and finalization are deterministic; they never trigger another LLM request.
    return finalize(narrative, ml, steps, peer, a)


def reporting_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: generates the guarded bilingual response."""
    response = generate_report(
        state["ml_data"],
        state["investigation_steps"],
        state["peer_benchmark"],
        state["analysis"],
    )
    return {"final_response": response}


def output_validation_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: last gate. Verify the response against the Python decision; repair or reject."""
    ml, a = state["ml_data"], state["analysis"]
    response = state["final_response"]
    simulator = build_simulator(ml, a.classification)

    issues = validate_response(response, a, ml, simulator)
    if not issues:
        return {"output_checks": {"passed": True, "corrections": []}}

    logger.warning("Output validation failed (%s); rebuilding from deterministic text", "; ".join(issues))
    repaired = finalize(None, ml, state["investigation_steps"], state["peer_benchmark"], a)
    remaining = validate_response(repaired, a, ml, simulator)
    if remaining:
        raise RuntimeError("Report failed output validation even after repair: " + "; ".join(remaining))
    return {"final_response": repaired, "output_checks": {"passed": False, "corrections": issues}}
