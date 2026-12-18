"""Final Python decision - the ONLY place an anomaly classification is produced.
Deterministic and explainable: every outcome carries the id of the rule that
produced it plus bilingual reasons built from verified numbers. The LLM never
sees a choice here; it receives the result and explains it.
Safety property: a definite class (TRUE_OPERATIONAL_OUTLIER / SEASONAL_PEAK) is only
possible when the validation layer says the evidence can support a classification
and no unresolved contradiction remains. Everything else is UNCERTAIN.
"""
from dataclasses import dataclass, field
from typing import List
from shared.schemas import MLAnomalyOutput
from . import config
from .validation import CONFLICT_TEXT, EvidenceValidation

OUTLIER = "TRUE_OPERATIONAL_OUTLIER"
SEASONAL = "SEASONAL_PEAK"
UNCERTAIN = "UNCERTAIN"
CLASSIFICATIONS = (OUTLIER, SEASONAL, UNCERTAIN)

@dataclass
class Decision:
    classification: str
    rule_id: str
    reasons_en: List[str] = field(default_factory=list)
    reasons_ar: List[str] = field(default_factory=list)

def _d(classification: str, rule_id: str, en: List[str], ar: List[str]) -> Decision:
    return Decision(classification, rule_id, en, ar)

def decide_classification(ml: MLAnomalyOutput, v: EvidenceValidation) -> Decision:
    s = v.signals
    # Gate 1: insufficient or unreliable evidence can never become a definite class.
    if not v.can_classify:
        en, ar = [], []
        if v.completeness == "INSUFFICIENT":
            labels = {"weather": ("weather data", "بيانات الطقس"), "peers": ("reliable peer-building data", "بيانات موثوقة للمباني المثيلة")}
            miss = [labels[m] for m in v.missing_evidence if m in labels]
            en.append("Classification withheld: " + " and ".join(m[0] for m in miss) + " unavailable.")
            ar.append("تم الامتناع عن التصنيف: " + " و".join(m[1] for m in miss) + " غير متاحة.")
        if v.reliability == "LOW":
            en.append("Classification withheld: the available evidence is not reliable enough.")
            ar.append("تم الامتناع عن التصنيف: الأدلة المتاحة غير موثوقة بما يكفي.")
        return _d(UNCERTAIN, "UNCERTAIN_INSUFFICIENT_EVIDENCE", en, ar)
    t = f"{s.temperature_c:g}"
    gap = f"{abs(s.peer_gap_pct):g}"
    if s.weather_signal == "EXTREME":
        if s.peer_signal == "ALIGNED":
            return _d(SEASONAL, "SEASONAL_WEATHER_AND_PEERS_ALIGNED",
                [f"Classification basis: outdoor temperature ({t}°C) is extreme and the building moves in line with {s.peers_count} peer buildings."],
                [f"أساس التصنيف: درجة الحرارة الخارجية ({t}°م) متطرفة والمبنى يتحرك بما يتوافق مع {s.peers_count} مبانٍ مثيلة."])
        if s.peer_signal == "MARGINAL" and ml.deviation_percentage < config.MINOR_DEVIATION_PCT:
            return _d(SEASONAL, "SEASONAL_MINOR_DEVIATION_UNDER_EXTREME_WEATHER",
                [f"Classification basis: outdoor temperature ({t}°C) is extreme and the deviation (+{ml.deviation_percentage}%) is minor."],
                [f"أساس التصنيف: درجة الحرارة الخارجية ({t}°م) متطرفة والانحراف (+{ml.deviation_percentage}%) طفيف."])
        if s.peer_signal == "ISOLATED" and s.peer_persistence == "PERSISTENT":
            return _d(OUTLIER, "OUTLIER_PERSISTENT_ISOLATED_UNDER_SHARED_WEATHER",
                [f"Classification basis: peer buildings faced the same extreme weather ({t}°C) yet the building stayed {gap} points above them across earlier observations too."],
                [f"أساس التصنيف: واجهت المباني المثيلة الطقس المتطرف نفسه ({t}°م) ومع ذلك بقي المبنى أعلى منها بمقدار {gap} نقطة في الملاحظات السابقة أيضاً."])
    if s.weather_signal == "MILD":
        if s.peer_signal == "ISOLATED":
            return _d(OUTLIER, "OUTLIER_ISOLATED_UNDER_NORMAL_WEATHER",
                [f"Classification basis: outdoor temperature ({t}°C) is not extreme and the building is {gap} points above {s.peers_count} peer buildings."],
                [f"أساس التصنيف: درجة الحرارة الخارجية ({t}°م) غير متطرفة والمبنى أعلى بمقدار {gap} نقطة من {s.peers_count} مبانٍ مثيلة."])
        if s.peer_signal == "ALIGNED" and s.weather_lookback == "SUSTAINED_EXTREME":
            return _d(SEASONAL, "SEASONAL_PEERS_ALIGNED_AFTER_SUSTAINED_WEATHER",
                [f"Classification basis: the building moves in line with {s.peers_count} peers and extreme temperatures were sustained in the preceding hours."],
                [f"أساس التصنيف: يتحرك المبنى بما يتوافق مع {s.peers_count} مبانٍ مثيلة واستمرت درجات الحرارة المتطرفة خلال الساعات السابقة."])
    if v.conflicts:
        en = ["Classification withheld: the evidence sources conflict. " + " ".join(CONFLICT_TEXT[c][0] for c in v.conflicts if c in CONFLICT_TEXT)]
        ar = ["تم الامتناع عن التصنيف: مصادر الأدلة متعارضة. " + " ".join(CONFLICT_TEXT[c][1] for c in v.conflicts if c in CONFLICT_TEXT)]
        return _d(UNCERTAIN, "UNCERTAIN_CONFLICTING_EVIDENCE", en, ar)

    return _d(UNCERTAIN, "UNCERTAIN_INCONCLUSIVE_EVIDENCE",
        ["Classification withheld: the available evidence is inconclusive."],
        ["تم الامتناع عن التصنيف: الأدلة المتاحة غير حاسمة."])
