"""Final Python decision node (pure Python, NO LLM).

Turns validated evidence into verified FACTS and the Python-approved classification.

  * Facts          -> become `confirmed_findings` (only statements the data supports).
  * Classification -> produced by `decision.decide_classification`; the reporting LLM
                      receives it as final and cannot change it.
  * Causes / hypotheses are NOT created here: the LLM proposes them, clearly labelled.

`verdict_hint` is kept as a backwards-compatible alias of the final classification.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from shared.schemas import MLAnomalyOutput, PeerBenchmarkResult

from .decision import Decision, decide_classification
from .state import GreenOpsState
from .validation import EvidenceValidation, validate_evidence

_WEEKDAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]


@dataclass
class EvidenceAnalysis:
    temperature_c: Optional[float] = None
    extreme_weather: bool = False
    peers_count: int = 0
    peers_avg_pct: float = 0.0
    peer_gap_pct: Optional[float] = None       # target deviation minus peers' average
    peers_aligned: bool = False
    peers_usable: bool = False
    peer_strength: str = "LOW"
    prev_kwh: Optional[float] = None
    jump_vs_prev_pct: Optional[float] = None
    sudden_jump: bool = False
    hour: Optional[int] = None
    weekday_en: str = ""
    weekday_ar: str = ""
    verdict_hint: str = "UNCERTAIN"            # alias of decision.classification
    missing_evidence: List[str] = field(default_factory=list)
    facts_en: List[str] = field(default_factory=list)
    facts_ar: List[str] = field(default_factory=list)
    fact_sources: List[str] = field(default_factory=list)   # evidence category of each fact
    validation: Optional[EvidenceValidation] = None
    decision: Optional[Decision] = None

    def fact(self, en: str, ar: str, source: str = "ml_detection") -> None:
        self.facts_en.append(en)
        self.facts_ar.append(ar)
        self.fact_sources.append(source)

    @property
    def classification(self) -> str:
        return self.decision.classification if self.decision else self.verdict_hint


def _signed(value: float) -> str:
    return f"+{value}" if value >= 0 else f"{value}"


def analyze_evidence(
    ml: MLAnomalyOutput,
    ev: Dict[str, Any],
    validation: Optional[EvidenceValidation] = None,
    tool_status: Optional[Dict[str, str]] = None,
) -> EvidenceAnalysis:
    v = validation or validate_evidence(ml, ev, tool_status)
    s = v.signals
    a = EvidenceAnalysis(validation=v, missing_evidence=list(v.missing_evidence))

    # --- the ML finding itself ---
    a.fact(f"Actual consumption was {ml.actual_kwh} kWh vs {ml.expected_kwh} kWh expected: "
           f"{ml.excess_kwh} kWh excess (+{ml.deviation_percentage}%).",
           f"الاستهلاك الفعلي {ml.actual_kwh} كيلوواط/ساعة مقابل {ml.expected_kwh} متوقع: "
           f"زيادة {ml.excess_kwh} كيلوواط/ساعة (+{ml.deviation_percentage}%).", "ml_detection")

    # --- time context (derived only from the timestamp) ---
    if s.timestamp_ok:
        dt = datetime.fromisoformat(ml.timestamp)
        a.hour = dt.hour
        a.weekday_en = dt.strftime("%A")
        a.weekday_ar = _WEEKDAYS_AR[dt.weekday()]
        a.fact(f"The reading was taken at {dt.strftime('%H:%M')} on a {a.weekday_en}.",
               f"القراءة سُجلت الساعة {dt.strftime('%H:%M')} يوم {a.weekday_ar}.", "time_context")

    # --- meter history ---
    if s.prev_kwh is not None:
        a.prev_kwh = s.prev_kwh
        a.jump_vs_prev_pct = s.jump_vs_prev_pct
        a.sudden_jump = s.sudden_jump
        older_en = older_ar = ""
        if "history_not_adjacent" in v.validation_warnings:
            older_en = f", recorded {s.prev_gap_hours:g} hours earlier"
            older_ar = f"، سُجلت قبل {s.prev_gap_hours:g} ساعة"
        a.fact(f"The previous available hourly reading was {s.prev_kwh} kWh "
               f"({_signed(s.jump_vs_prev_pct)}% change{older_en}).",
               f"كانت آخر قراءة ساعية متاحة {s.prev_kwh} كيلوواط/ساعة "
               f"(تغير بنسبة {_signed(s.jump_vs_prev_pct)}%{older_ar}).", "meter_history")
    else:
        a.fact("No valid previous meter reading was available.",
               "لم تتوفر قراءة سابقة صالحة للعداد.", "meter_history")

    # --- weather ---
    if s.weather_usable:
        a.temperature_c = s.temperature_c
        a.extreme_weather = s.extreme_weather
        label_en = "extreme" if s.extreme_weather else "non-extreme"
        label_ar = "متطرفة" if s.extreme_weather else "غير متطرفة"
        a.fact(f"Recorded outdoor temperature was {s.temperature_c}°C "
               f"({label_en} according to the configured threshold).",
               f"درجة الحرارة الخارجية المسجلة كانت {s.temperature_c}°م "
               f"(ظروف {label_ar} وفق الحدود المحددة).", "weather")
        weather = ev.get("get_weather_context", {})
        # Extra weather metrics are used only if the data provider supplies them.
        avg_24 = weather.get("temperature_24h_avg")
        avg_72 = weather.get("temperature_72h_avg")
        extreme_hours = weather.get("extreme_hours_24h")
        if avg_24 is not None:
            a.fact(f"The 24-hour average outdoor temperature was {avg_24}°C.",
                   f"متوسط درجة الحرارة الخارجية خلال 24 ساعة كان {avg_24}°م.", "weather")
        if avg_72 is not None:
            a.fact(f"The 72-hour average outdoor temperature was {avg_72}°C.",
                   f"متوسط درجة الحرارة الخارجية خلال 72 ساعة كان {avg_72}°م.", "weather")
        if extreme_hours is not None:
            a.fact(f"{extreme_hours} extreme-temperature observations were recorded during the previous 24 hours.",
                   f"تم تسجيل {extreme_hours} قراءة لدرجات حرارة متطرفة خلال آخر 24 ساعة.", "weather")
    elif s.weather_present:
        a.fact("The weather record contained an implausible temperature and was ignored. "
               "Weather cannot be confirmed or ruled out as an explanation.",
               "سجل الطقس يحتوي على درجة حرارة غير منطقية وتم تجاهله، "
               "لذلك لا يمكن تأكيد الطقس أو استبعاده كتفسير.", "weather")
    else:
        a.fact("No weather record was available for this timestamp. "
               "Weather cannot be confirmed or ruled out as an explanation.",
               "لا توجد بيانات طقس متاحة لهذا التوقيت، "
               "لذلك لا يمكن تأكيد الطقس أو استبعاده كتفسير.", "weather")

    # --- peers ---
    a.peers_count = s.peers_count if s.peers_present else 0
    a.peers_avg_pct = s.peers_avg_pct if s.peers_avg_pct is not None else 0.0
    a.peers_usable = s.peers_usable
    if s.peers_usable:
        a.peer_strength = s.peer_strength
        a.peer_gap_pct = s.peer_gap_pct
        a.peers_aligned = s.peers_aligned
        relation_en, relation_ar = {
            "ALIGNED": ("aligned with", "متوافق مع"),
            "PEERS_HIGHER": ("below", "أقل من"),
        }.get(s.peer_signal, ("above", "أعلى من"))
        a.fact(f"Target deviation (+{ml.deviation_percentage}%) is "
               f"{relation_en} {s.peers_count} qualified peer buildings "
               f"(average {s.peers_avg_pct}%, evidence {s.peer_strength}).",
               f"انحراف المبنى المستهدف (+{ml.deviation_percentage}%) "
               f"{relation_ar} {s.peers_count} مبانٍ مثيلة مؤهلة "
               f"(المتوسط {s.peers_avg_pct}%، قوة الدليل {s.peer_strength}).", "peers")
    else:
        a.fact("Reliable peer-building evidence was insufficient for a confident comparison.",
               "الأدلة الموثوقة من المباني المثيلة غير كافية لإجراء مقارنة حاسمة.", "peers")

    # --- follow-up evidence (only present when conditional investigation ran) ---
    if s.peer_persistence in ("PERSISTENT", "NOT_PERSISTENT"):
        persisted = s.peer_persistence == "PERSISTENT"
        a.fact(f"Across {s.persistence_observations} earlier observations the building "
               f"{'stayed above' if persisted else 'did not stay above'} its peers.",
               f"عبر {s.persistence_observations} ملاحظات سابقة "
               f"{'بقي المبنى أعلى من' if persisted else 'لم يبق المبنى أعلى من'} المباني المثيلة.", "peers")
    if s.weather_lookback in ("SUSTAINED_EXTREME", "NOT_SUSTAINED"):
        sustained = s.weather_lookback == "SUSTAINED_EXTREME"
        a.fact(f"Extreme temperatures were {'sustained' if sustained else 'not sustained'} "
               f"in {s.lookback_observations} earlier observations.",
               f"درجات الحرارة المتطرفة {'استمرت' if sustained else 'لم تستمر'} "
               f"في {s.lookback_observations} ملاحظات سابقة.", "weather")

    # --- the Python-approved decision ---
    a.decision = decide_classification(ml, v)
    a.verdict_hint = a.decision.classification
    for en, ar in zip(a.decision.reasons_en, a.decision.reasons_ar):
        a.fact(en, ar, "decision")
    return a


def build_peer_benchmark(ml: MLAnomalyOutput, a: EvidenceAnalysis) -> PeerBenchmarkResult:
    """Build the PeerBenchmarkResult deterministically (the LLM never writes it)."""
    if a.peers_usable:
        en = (f"Target deviation is +{ml.deviation_percentage}% vs {a.peers_avg_pct}% average "
              f"across {a.peers_count} peer buildings.")
        ar = (f"انحراف المبنى المستهدف +{ml.deviation_percentage}% مقابل متوسط {a.peers_avg_pct}% "
              f"لـ {a.peers_count} مبانٍ مثيلة.")
        strength = a.peer_strength
    elif a.peers_count:
        en = (f"Only {a.peers_count} peer building(s) with comparable data; "
              "the benchmark is too limited to rely on.")
        ar = (f"يوجد {a.peers_count} مبنى مثيل فقط ببيانات قابلة للمقارنة؛ "
              "المقارنة محدودة جداً ولا يُعتمد عليها.")
        strength = "LOW"
    else:
        en = "No peer buildings with comparable data were available; benchmark evidence is weak."
        ar = "لا توجد مبانٍ مثيلة ببيانات قابلة للمقارنة؛ دليل المقارنة ضعيف."
        strength = "LOW"
    return PeerBenchmarkResult(
        site_id=ml.site_id, building_type=ml.sub_primaryspaceusage,
        compared_buildings_count=a.peers_count, target_deviation_pct=ml.deviation_percentage,
        peers_avg_deviation_pct=a.peers_avg_pct, evidence_strength=strength,
        summary_en=en, summary_ar=ar)


def analysis_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node (final decision): `ml_data` + `evidence` -> `analysis` + `peer_benchmark`."""
    ml = state["ml_data"]
    a = analyze_evidence(ml, state["evidence"], state.get("validation"), state.get("tool_status"))
    return {"analysis": a, "peer_benchmark": build_peer_benchmark(ml, a)}


final_decision_node = analysis_node
