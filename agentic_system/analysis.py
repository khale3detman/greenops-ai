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

    # --- meter history (compare with the reading just before the flagged hour) ---
    history = [r for r in ev.get("get_meter_history", []) if r.get("timestamp") != ml.timestamp]
    if history and history[-1].get("actual_kwh"):
        prev = history[-1]["actual_kwh"]
        a.prev_kwh = prev
        a.jump_vs_prev_pct = round((ml.actual_kwh - prev) / prev * 100, 1)
        a.sudden_jump = a.jump_vs_prev_pct >= config.SUDDEN_JUMP_PCT
        a.fact(f"The previous hourly reading was {prev} kWh "
               f"({_signed(a.jump_vs_prev_pct)}% change to the flagged hour).",
               f"القراءة الساعية السابقة كانت {prev} كيلوواط/ساعة "
               f"(تغيّر {_signed(a.jump_vs_prev_pct)}% حتى الساعة المرصودة).")
    else:
        a.missing_evidence.append("meter_history")
        a.fact("No earlier meter readings were available for this building.",
               "لا توجد قراءات سابقة متاحة لهذا المبنى.")

    # --- weather ---
    temp = ev.get("get_weather_context", {}).get("air_temperature")
    if temp is None:
        a.missing_evidence.append("weather")
        a.fact("No weather record was available for this timestamp, so weather could neither be "
               "confirmed nor ruled out as an explanation.",
               "لا يوجد سجل طقس لهذا التوقيت، لذلك لا يمكن تأكيد الطقس كتفسير ولا استبعاده.")
    else:
        a.temperature_c = float(temp)
        a.extreme_weather = temp >= config.EXTREME_HEAT_C or temp <= config.EXTREME_COLD_C
        label_en = "extreme" if a.extreme_weather else "mild"
        label_ar = "متطرفة" if a.extreme_weather else "معتدلة"
        a.fact(f"Outdoor temperature was {temp}°C ({label_en} conditions).",
               f"درجة الحرارة الخارجية كانت {temp}°م (ظروف {label_ar}).")

    # --- peers ---
    peers = ev.get("compare_peer_buildings", {})
    if "error" in peers or peers.get("compared_buildings_count", 0) == 0:
        a.missing_evidence.append("peers")
        a.fact("No comparable peer-building data was available at this timestamp.",
               "لا توجد بيانات مبانٍ مثيلة قابلة للمقارنة في هذا التوقيت.")
    else:
        a.peers_count = peers["compared_buildings_count"]
        a.peers_avg_pct = peers["peers_avg_deviation_pct"]
        a.peer_strength = peers.get("evidence_strength", "LOW")
        a.peer_gap_pct = round(ml.deviation_percentage - a.peers_avg_pct, 1)
        a.peers_aligned = abs(a.peer_gap_pct) <= config.PEER_TOLERANCE_PCT
        if a.peers_aligned:
            rel_en, rel_ar = "in line with", "متوافق مع"
        elif a.peer_gap_pct > 0:
            rel_en, rel_ar = "well above", "أعلى بكثير من"
        else:
            rel_en, rel_ar = "below", "أقل من"
        a.fact(f"Target deviation (+{ml.deviation_percentage}%) is {rel_en} {a.peers_count} "
               f"peer buildings (avg {a.peers_avg_pct}%).",
               f"انحراف المبنى (+{ml.deviation_percentage}%) {rel_ar} {a.peers_count} "
               f"مبانٍ مثيلة (متوسط {a.peers_avg_pct}%).")

    # --- rule-based verdict hint ---
    # An operational outlier can only be claimed when weather is KNOWN to be non-extreme:
    # missing weather data must never be read as "no seasonal explanation".
    weather_known = a.temperature_c is not None
    if weather_known and a.peers_aligned and (
        a.extreme_weather or ml.deviation_percentage < config.MINOR_DEVIATION_PCT
    ):
        a.verdict_hint = "SEASONAL_PEAK"
    elif (weather_known and a.peers_count and not a.peers_aligned
          and a.peer_gap_pct > 0 and not a.extreme_weather):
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
    """LangGraph node: reads `ml_data` + `evidence`, writes `analysis` + `peer_benchmark`."""
    ml = state["ml_data"]
    a = analyze_evidence(ml, state["evidence"])
    return {"analysis": a, "peer_benchmark": build_peer_benchmark(ml, a)}