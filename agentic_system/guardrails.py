"""Reporting guardrails - deterministic checks on every piece of LLM-written text.
Two layers use the same primitives:
  1. `check_pair` runs on each LLM-written item (summary body, explanation,
     recommendation) *before* it can enter the report. A failing item is replaced
     by deterministic text; the LLM is never asked again (no extra LLM calls).
  2. `validate_response` is the last gate on the assembled response.
The checks are heuristics (regex and number matching), not semantic understanding.
They are deliberately conservative: when in doubt an item is replaced, because the
deterministic fallback text is always safe and complete.
"""
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set, Tuple
from shared.schemas import GreenOpsAnalysisResponse, MLAnomalyOutput
from .decision import OUTLIER, SEASONAL, UNCERTAIN

# ----------------------------------------------------------------------------
# Text primitives
# ----------------------------------------------------------------------------
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")
_LATIN_LETTERS = re.compile(r"[A-Za-z]")
_NUMBER = re.compile(
    r"(?P<num>\d+(?:[.,]\d+)?)\s*(?P<unit>%|٪|percent|kwh|kw|kg|co2|usd|\$|egp|جنيه|كيلو\w*)?",
    re.IGNORECASE,
)


def normalize_digits(text: str) -> str:
    return text.translate(_ARABIC_DIGITS)


def numbers_in(text: str) -> List[Tuple[float, bool]]:
    """Every number in the text as (value, has_unit). Arabic-Indic digits are normalised."""
    out: List[Tuple[float, bool]] = []
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalize_digits(text))
    for m in _NUMBER.finditer(cleaned):
        value = float(m.group("num").replace(",", "."))
        out.append((value, bool(m.group("unit"))))
    return out


def _has_arabic(text: str) -> bool:
    return bool(_ARABIC_LETTERS.search(text))


def _arabic_ratio(text: str) -> float:
    ar = len(_ARABIC_LETTERS.findall(text))
    lat = len(_LATIN_LETTERS.findall(text))
    return ar / (ar + lat) if (ar + lat) else 0.0


# ----------------------------------------------------------------------------
# Pattern lists (English, Arabic)
# ----------------------------------------------------------------------------
_OUTLIER_TERMS = (
    "operational outlier", "operational waste", "energy waste", "wasting energy", "true outlier",
    "هدر تشغيلي", "هدر في الطاقة", "هدر الطاقة", "شذوذ تشغيلي",
)
_SEASONAL_TERMS = (
    "seasonal peak", "justified peak", "false alarm",
    "ذروة موسمية", "ذروة مبررة", "إنذار كاذب",
)
_CERTAINTY = re.compile(
    r"\b(definitely|certainly|undoubtedly|without (?:a )?doubt|proves?|proven|"
    r"(?<!not )(?<!no )(?<!never )guarantee[sd]?|"
    r"will (?:save|reduce|cut|eliminate)|is caused by|was caused by|is due to|"
    r"confirmed (?:that|waste|fault|leak))\b|"
    r"(بالتأكيد|حتماً|حتما|بلا شك|يثبت|(?<!غير )مضمون|ضماناً|سيوفر|سيخفض|سيقلل)",
    re.IGNORECASE,
)
_INTERVENTION = re.compile(
    r"\b(replace|repair|retrofit|shut ?down|switch off|turn off|disconnect|install|upgrade|"
    r"reschedule|adjust (?:the )?set ?points?|reduce (?:the )?(?:load|consumption)|dispatch)\b|"
    r"(استبدل|أصلح|إصلاح|أوقف|افصل|ركّب|اضبط|خفّض الحمل|أرسل فريق)",
    re.IGNORECASE,
)
_IMPACT_WORDS = re.compile(
    r"\b(sav(?:e|es|ing|ings)|costs?|co2|emissions?|reduc\w+)\b|(توفير|توفر|خفض|تقليل|تكلفة|انبعاث)",
    re.IGNORECASE,
)

# Mandatory classification labels (applied by Python, never by the LLM).
LABELS = {
    OUTLIER: ("TRUE OPERATIONAL OUTLIER: ", "هدر تشغيلي محتمل: "),
    SEASONAL: ("SEASONAL PEAK: ", "ذروة موسمية: "),
}
PRELIM_EN = "PRELIMINARY ASSESSMENT (incomplete evidence): "
PRELIM_AR = "تقييم أولي (أدلة غير مكتملة): "

SOURCE_LABELS = {
    "ml_detection": ("ML detection", "رصد نموذج التعلم الآلي"),
    "time_context": ("time of the reading", "توقيت القراءة"),
    "meter_history": ("meter history", "السجل التاريخي للعداد"),
    "weather": ("weather data", "بيانات الطقس"),
    "peers": ("peer comparison", "مقارنة المباني المثيلة"),
}


def _contains_any(text: str, terms: Iterable[str]) -> Optional[str]:
    low = text.lower()
    return next((t for t in terms if t in low), None)


def forbidden_class_terms(classification: str) -> Tuple[str, ...]:
    """Class names that must NOT appear in a report with this classification."""
    if classification == OUTLIER:
        return _SEASONAL_TERMS
    if classification == SEASONAL:
        return _OUTLIER_TERMS
    return _OUTLIER_TERMS + _SEASONAL_TERMS     # UNCERTAIN names neither class


# ----------------------------------------------------------------------------
# Context and item-level checks
# ----------------------------------------------------------------------------
@dataclass
class GuardContext:
    classification: str
    allowed_numbers: Set[float] = field(default_factory=set)
    impact_numbers: Set[float] = field(default_factory=set)    # numbers allowed in saving/impact claims
    available_sources: List[str] = field(default_factory=list)


def _round_set(values: Iterable[float]) -> Set[float]:
    out: Set[float] = set()
    for v in values:
        out.add(round(v, 2))
        out.add(float(round(v)))
    return out


def build_context(ml: MLAnomalyOutput, a, sim) -> GuardContext:
    """Numbers the report may legitimately mention: verified facts, ML input, simulator."""
    nums: List[float] = [ml.actual_kwh, ml.expected_kwh, ml.excess_kwh, ml.deviation_percentage, ml.sqm]
    for text in a.facts_en + a.facts_ar:
        nums.extend(v for v, _ in numbers_in(text))
    impact = [
        sim.potential_energy_savings_kwh, sim.potential_cost_savings, sim.potential_co2_reduction_kg,
        sim.excess_kwh, sim.default_reduction_rate * 100,
    ] if sim.excess_kwh > 0 else []
    return GuardContext(
        classification=a.classification,
        allowed_numbers=_round_set(nums + impact),
        impact_numbers=_round_set(impact),
        available_sources=list(a.validation.available_sources) if a.validation else ["ml_detection"],
    )


def _unsupported_number(text: str, allowed: Set[float]) -> Optional[float]:
    for value, has_unit in numbers_in(text):
        if round(value, 2) in allowed or float(round(value)) in allowed:
            continue
        if not has_unit and value == int(value) and 1 <= value <= 9:
            continue                      # "step 2", "3 recommendations": not a measurement
        return value
    return None


def check_pair(en: str, ar: str, ctx: GuardContext, role: str) -> Optional[str]:
    """Return the reason an English/Arabic item must be rejected, or None if it is acceptable.

    role: "summary" | "explanation" | "recommendation"
    """
    if not en.strip() or not ar.strip():
        return "empty_text"
    if not _has_arabic(ar) or _arabic_ratio(ar) < 0.5:
        return "arabic_text_not_arabic"
    if _arabic_ratio(en) > 0.2:
        return "english_text_not_english"

    en_nums = {round(v, 2) for v, _ in numbers_in(en)}
    ar_nums = {round(v, 2) for v, _ in numbers_in(ar)}
    if en_nums != ar_nums:
        return "bilingual_number_mismatch"

    bad = _unsupported_number(en, ctx.allowed_numbers) or _unsupported_number(ar, ctx.allowed_numbers)
    if bad is not None:
        return f"unsupported_number:{bad:g}"

    both = f"{en}\n{ar}"
    if _CERTAINTY.search(both):
        return "overconfident_claim"
    term = _contains_any(both, forbidden_class_terms(ctx.classification))
    if term:
        return f"contradicts_classification:{term}"

    if _IMPACT_WORDS.search(both) and (en_nums | ar_nums) and not (en_nums | ar_nums) <= ctx.impact_numbers:
        return "unsupported_impact_claim"
    if role == "recommendation" and ctx.classification in (SEASONAL, UNCERTAIN) and _INTERVENTION.search(both):
        return "intervention_without_confirmed_anomaly"
    return None


def clean_refs(refs: Iterable[str], ctx: GuardContext) -> List[str]:
    """Keep only evidence references that point to evidence that is actually usable."""
    seen: List[str] = []
    for ref in refs:
        ref = str(ref).strip().lower()
        if ref in ctx.available_sources and ref not in seen:
            seen.append(ref)
    return seen


def source_suffix(refs: List[str]) -> Tuple[str, str]:
    """Deterministic bilingual tag that labels a hypothesis and what it relies on."""
    if refs:
        en = ", ".join(SOURCE_LABELS[r][0] for r in refs if r in SOURCE_LABELS)
        ar = "، ".join(SOURCE_LABELS[r][1] for r in refs if r in SOURCE_LABELS)
        return f" (Possible explanation based on: {en}.)", f" (تفسير محتمل مبني على: {ar}.)"
    return (" (Possible explanation, not directly supported by the collected evidence.)",
            " (تفسير محتمل، غير مدعوم مباشرة بالأدلة التي تم جمعها.)")


# ----------------------------------------------------------------------------
# Final output validation
# ----------------------------------------------------------------------------
def validate_response(resp: GreenOpsAnalysisResponse, a, ml: MLAnomalyOutput, sim) -> List[str]:
    """Check the assembled report against the Python decision. Returns a list of problems."""
    issues: List[str] = []
    ctx = build_context(ml, a, sim)
    cls = a.classification

    if resp.anomaly_type != cls:
        issues.append(f"classification_changed:{resp.anomaly_type}!={cls}")
    if a.decision and resp.decision_rule != a.decision.rule_id:
        issues.append("decision_rule_mismatch")

    # summary labels
    if cls == UNCERTAIN:
        if not resp.executive_summary_en.startswith(PRELIM_EN) or not resp.executive_summary_ar.startswith(PRELIM_AR):
            issues.append("uncertain_summary_not_preliminary")
    else:
        label_en, label_ar = LABELS[cls]
        if not resp.executive_summary_en.startswith(label_en) or not resp.executive_summary_ar.startswith(label_ar):
            issues.append("summary_label_mismatch")
        if resp.executive_summary_en.startswith(PRELIM_EN):
            issues.append("confirmed_summary_marked_preliminary")

    # confirmed findings are exactly the verified facts, and every list is bilingual-aligned
    ev = resp.evidence
    if ev.confirmed_findings_en != a.facts_en or ev.confirmed_findings_ar != a.facts_ar:
        issues.append("confirmed_findings_not_verified_facts")
    if len(ev.possible_explanations_en) != len(ev.possible_explanations_ar):
        issues.append("explanations_not_aligned")
    if ev.explanation_sources and len(ev.explanation_sources) != len(ev.possible_explanations_en):
        issues.append("explanation_sources_not_aligned")

    # text that the LLM can influence
    texts: List[Tuple[str, str, str, str]] = [
        ("summary", "summary", resp.executive_summary_en, resp.executive_summary_ar)
    ]
    texts += [("explanation", f"explanation[{i}]", e, r)
              for i, (e, r) in enumerate(zip(ev.possible_explanations_en, ev.possible_explanations_ar))]
    texts += [("recommendation", f"recommendation[{i}]", f"{r.action_en} {r.expected_impact_en}",
               f"{r.action_ar} {r.expected_impact_ar}") for i, r in enumerate(resp.recommendations)]
    for role, where, en, ar in texts:
        reason = check_pair(en, ar, ctx, role)
        if reason:
            issues.append(f"{where}:{reason}")

    # recommendations
    recs = resp.recommendations
    if not recs:
        issues.append("no_recommendations")
    elif [r.priority for r in recs] != list(range(1, len(recs) + 1)):
        issues.append("recommendation_priorities_invalid")

    # no savings claims without a confirmed anomaly
    if cls != OUTLIER and (resp.simulator_params.excess_kwh != 0
                           or resp.simulator_params.potential_energy_savings_kwh != 0):
        issues.append("savings_claimed_without_confirmed_anomaly")

    # evidence quality must mirror the validation layer
    if a.validation and resp.evidence_quality and (
        resp.evidence_quality.completeness != a.validation.completeness
        or resp.evidence_quality.can_classify != a.validation.can_classify
    ):
        issues.append("evidence_quality_mismatch")
    return issues
