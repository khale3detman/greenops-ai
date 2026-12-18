"""Evidence analysis & validation (node 2 of the workflow) - pure Python, NO LLM.
Turns the raw tool output into verified FACTS and a rule-based verdict HINT.
  * Facts  -> later become `confirmed_findings` (only statements the data supports).
  * Hint   -> a suggestion for the reporting agent. Inferences/causes are NOT created
              here: the LLM puts those in `possible_explanations`.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from shared.schemas import MLAnomalyOutput, PeerBenchmarkResult
from . import config
from .state import GreenOpsState
_WEEKDAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]

@dataclass
class EvidenceAnalysis:
    temperature_c: Optional[float] = None
    extreme_weather: bool = False
    peers_count: int = 0
    peers_avg_pct: float = 0.0
    peer_gap_pct: Optional[float] = None       # target deviation minus peers' average
    peers_aligned: bool = False
    peer_strength: str = "LOW"
    prev_kwh: Optional[float] = None
    jump_vs_prev_pct: Optional[float] = None
    sudden_jump: bool = False
    hour: Optional[int] = None
    weekday_en: str = ""
    weekday_ar: str = ""
    verdict_hint: str = "UNCERTAIN"            # SEASONAL_PEAK | TRUE_OPERATIONAL_OUTLIER | UNCERTAIN
    missing_evidence: List[str] = field(default_factory=list)
    facts_en: List[str] = field(default_factory=list)
    facts_ar: List[str] = field(default_factory=list)

    def fact(self, en: str, ar: str) -> None:
        self.facts_en.append(en)
        self.facts_ar.append(ar)

def _signed(value: float) -> str:
    return f"+{value}" if value >= 0 else f"{value}"

def analyze_evidence(ml: MLAnomalyOutput, ev: Dict[str, Any]) -> EvidenceAnalysis:
    a = EvidenceAnalysis()
    # --- the ML finding itself ---
    a.fact(f"Actual consumption was {ml.actual_kwh} kWh vs {ml.expected_kwh} kWh expected: "
           f"{ml.excess_kwh} kWh excess (+{ml.deviation_percentage}%).",
           f"الاستهلاك الفعلي {ml.actual_kwh} كيلوواط/ساعة مقابل {ml.expected_kwh} متوقع: "
           f"زيادة {ml.excess_kwh} كيلوواط/ساعة (+{ml.deviation_percentage}%).")
    # --- time context (derived only from the timestamp) ---
    try:
        dt = datetime.fromisoformat(ml.timestamp)
        a.hour = dt.hour
        a.weekday_en = dt.strftime("%A")
        a.weekday_ar = _WEEKDAYS_AR[dt.weekday()]
        a.fact(f"The reading was taken at {dt.strftime('%H:%M')} on a {a.weekday_en}.",
               f"القراءة سُجلت الساعة {dt.strftime('%H:%M')} يوم {a.weekday_ar}.")
    except ValueError:
        a.missing_evidence.append("timestamp_unparseable")
    # --- meter history ---
    history = ev.get("get_meter_history", [])
    if not isinstance(history, list):
        history = []
    valid_history = [
        r for r in history
        if r.get("timestamp") != ml.timestamp
        and r.get("actual_kwh") is not None
        and float(r.get("actual_kwh", 0)) > 0
    ]
    if valid_history:
        previous = valid_history[-1]
        prev = float(previous["actual_kwh"])
        a.prev_kwh = prev
        a.jump_vs_prev_pct = round(
            (ml.actual_kwh - prev) / prev * 100, 1
        )
        a.sudden_jump = (
            a.jump_vs_prev_pct >= config.SUDDEN_JUMP_PCT
        )
        a.fact(
            f"The previous available hourly reading was {prev} kWh "
            f"({_signed(a.jump_vs_prev_pct)}% change).",
            f"كانت آخر قراءة ساعية متاحة {prev} كيلوواط/ساعة "
            f"(تغير بنسبة {_signed(a.jump_vs_prev_pct)}%)."
        )
    else:
        a.missing_evidence.append("meter_history")
        a.fact(
            "No valid previous meter reading was available.",
            "لم تتوفر قراءة سابقة صالحة للعداد."
        )
     # --- weather ---
    weather = ev.get("get_weather_context", {})
    temp = weather.get("air_temperature")
    if temp is None:
        a.missing_evidence.append("weather")
        a.fact(
            "No weather record was available for this timestamp. "
            "Weather cannot be confirmed or ruled out as an explanation.",
            "لا توجد بيانات طقس متاحة لهذا التوقيت، "
            "لذلك لا يمكن تأكيد الطقس أو استبعاده كتفسير."
        )
    else:
        a.temperature_c = float(temp)
        a.extreme_weather = (
            a.temperature_c >= config.EXTREME_HEAT_C
            or a.temperature_c <= config.EXTREME_COLD_C
        )
        label_en = "extreme" if a.extreme_weather else "non-extreme"
        label_ar = "متطرفة" if a.extreme_weather else "غير متطرفة"
        a.fact(
            f"Recorded outdoor temperature was {a.temperature_c}°C "
            f"({label_en} according to the configured threshold).",
            f"درجة الحرارة الخارجية المسجلة كانت {a.temperature_c}°م "
            f"(ظروف {label_ar} وفق الحدود المحددة)."
        )
        # Extra weather metrics are used only if the data provider supplies them.
        avg_24 = weather.get("temperature_24h_avg")
        avg_72 = weather.get("temperature_72h_avg")
        extreme_hours = weather.get("extreme_hours_24h")
        if avg_24 is not None:
            a.fact(
                f"The 24-hour average outdoor temperature was {avg_24}°C.",
                f"متوسط درجة الحرارة الخارجية خلال 24 ساعة كان {avg_24}°م."
            )
        if avg_72 is not None:
            a.fact(
                f"The 72-hour average outdoor temperature was {avg_72}°C.",
                f"متوسط درجة الحرارة الخارجية خلال 72 ساعة كان {avg_72}°م."
            )
        if extreme_hours is not None:
            a.fact(
                f"{extreme_hours} extreme-temperature observations "
                "were recorded during the previous 24 hours.",
                f"تم تسجيل {extreme_hours} قراءة لدرجات حرارة متطرفة "
                "خلال آخر 24 ساعة."
            )   
    # --- peers ---
    peers = ev.get("compare_peer_buildings", {})
    peer_count = peers.get("compared_buildings_count", 0)
    if (
        "error" in peers
        or peer_count < config.MIN_RELIABLE_PEERS
        or peers.get("evidence_strength", "LOW") == "LOW"
        or peers.get("peers_avg_deviation_pct") is None
    ):
        a.missing_evidence.append("peers")
        a.peer_strength = "LOW"
        a.fact(
            "Reliable peer-building evidence was insufficient "
            "for a confident comparison.",
            "الأدلة الموثوقة من المباني المثيلة غير كافية "
            "لإجراء مقارنة حاسمة."
        )
    else:
        a.peers_count = peer_count
        a.peers_avg_pct = float(
            peers["peers_avg_deviation_pct"]
        )
        a.peer_strength = peers["evidence_strength"]
        a.peer_gap_pct = round(
            ml.deviation_percentage - a.peers_avg_pct, 1
        )
        # Prefer a tolerance calculated by the data provider.
        tolerance = peers.get(
            "peer_tolerance_pct",
            config.PEER_TOLERANCE_PCT
        )
        a.peers_aligned = (
            abs(a.peer_gap_pct) <= float(tolerance)
        )
        if a.peers_aligned:
            relation_en = "aligned with"
            relation_ar = "متوافق مع"
        elif a.peer_gap_pct > 0:
            relation_en = "above"
            relation_ar = "أعلى من"
        else:
            relation_en = "below"
            relation_ar = "أقل من"
        a.fact(
            f"Target deviation (+{ml.deviation_percentage}%) is "
            f"{relation_en} {a.peers_count} qualified peer buildings "
            f"(average {a.peers_avg_pct}%, evidence {a.peer_strength}).",
            f"انحراف المبنى المستهدف (+{ml.deviation_percentage}%) "
            f"{relation_ar} {a.peers_count} مبانٍ مثيلة مؤهلة "
            f"(المتوسط {a.peers_avg_pct}%، قوة الدليل {a.peer_strength})."
        )
    # --- conservative rule-based verdict ---
    from .evidence_validation import validate_evidence
    validation = validate_evidence(ev)
    weather_known = a.temperature_c is not None
    peers_reliable = (
        a.peers_count >= config.MIN_RELIABLE_PEERS
        and a.peer_strength in ("MODERATE", "HIGH")
        and a.peer_gap_pct is not None
    )
    if not validation["can_classify"]:
        a.verdict_hint = "UNCERTAIN"
    elif (
        weather_known
        and a.extreme_weather
        and (
            ml.deviation_percentage < config.MINOR_DEVIATION_PCT
            or (peers_reliable and a.peers_aligned)
        )
    ):
        a.verdict_hint = "SEASONAL_PEAK"
    elif (
        weather_known
        and not a.extreme_weather
        and peers_reliable
        and not a.peers_aligned
        and a.peer_gap_pct > config.PEER_TOLERANCE_PCT
    ):
        a.verdict_hint = "TRUE_OPERATIONAL_OUTLIER"
    else:
        a.verdict_hint = "UNCERTAIN"
    return a
 
def build_peer_benchmark(ml: MLAnomalyOutput, a: EvidenceAnalysis) -> PeerBenchmarkResult:
    """Build the PeerBenchmarkResult deterministically (the LLM never writes it)."""
    if a.peers_count:
        en = (f"Target deviation is +{ml.deviation_percentage}% vs {a.peers_avg_pct}% average "
              f"across {a.peers_count} peer buildings.")
        ar = (f"انحراف المبنى المستهدف +{ml.deviation_percentage}% مقابل متوسط {a.peers_avg_pct}% "
              f"لـ {a.peers_count} مبانٍ مثيلة.")
    else:
        en = "No peer buildings with comparable data were available; benchmark evidence is weak."
        ar = "لا توجد مبانٍ مثيلة ببيانات قابلة للمقارنة؛ دليل المقارنة ضعيف."
    return PeerBenchmarkResult(
        site_id=ml.site_id, building_type=ml.sub_primaryspaceusage,
        compared_buildings_count=a.peers_count, target_deviation_pct=ml.deviation_percentage,
        peers_avg_deviation_pct=a.peers_avg_pct, evidence_strength=a.peer_strength,
        summary_en=en, summary_ar=ar)

def analysis_node(state: GreenOpsState) -> GreenOpsState:
    """Final Python decision node; never delegates classification to the LLM."""
    from .evidence_validation import validate_evidence
    ml = state["ml_data"]
    validation = validate_evidence(state["evidence"])
    a = analyze_evidence(ml, state["evidence"])
    a.missing_evidence = sorted(set(a.missing_evidence + validation["missing_evidence"]))
    return {"analysis": a, "validation": validation, "peer_benchmark": build_peer_benchmark(ml, a)}
