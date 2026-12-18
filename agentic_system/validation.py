"""Evidence Validation Layer - pure Python, NO LLM.

Judges the collected evidence along three independent dimensions *before* any
classification is attempted:

  * completeness - is the evidence needed for a classification present?
  * reliability  - did the tools work, and are the values usable and plausible?
  * consistency  - do the sources point to the same interpretation?

It also turns raw tool output into `EvidenceSignals`, the single place where
thresholds are applied, so validation and the decision engine can never disagree
about what the evidence says.

Note on peer evidence: the database tool's `evidence_strength` measures how far
the target sits ABOVE its peers, not how trustworthy the comparison is. Peers that
move together with the target therefore always come back as "LOW". Reliability is
judged here from the number and validity of peer observations instead, and the
tool's strength is only used as a signal on the operational-outlier path.
"""
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from shared.schemas import MLAnomalyOutput

from . import config
from .state import GreenOpsState

TOOL_NAMES = (
    "get_building_profile",
    "get_meter_history",
    "get_weather_context",
    "compare_peer_buildings",
)
DECISIVE_TOOLS = ("get_weather_context", "compare_peer_buildings")

# Warnings that make the premise itself unusable.
BLOCKING_WARNINGS = {"ml_expected_nonpositive", "ml_no_excess"}

# code -> (English, Arabic). Used for the report, never for decisions.
WARNING_TEXT: Dict[str, Tuple[str, str]] = {
    "tool_failed": (
        "At least one investigation tool failed and could not be recovered.",
        "فشلت أداة تحقيق واحدة على الأقل ولم يمكن استرجاعها.",
    ),
    "weather_value_implausible": (
        "The weather record contained an implausible temperature and was ignored.",
        "سجل الطقس يحتوي على درجة حرارة غير منطقية وتم تجاهله.",
    ),
    "history_short": (
        "Only a short meter history was available.",
        "السجل التاريخي المتاح للعداد قصير.",
    ),
    "history_not_adjacent": (
        "The previous meter reading is not adjacent in time to the anomaly.",
        "آخر قراءة سابقة للعداد ليست قريبة زمنياً من وقت الشذوذ.",
    ),
    "peers_insufficient": (
        "Too few comparable peer buildings reported data for a reliable comparison.",
        "عدد المباني المثيلة ذات البيانات غير كافٍ لمقارنة موثوقة.",
    ),
    "peers_minimum_count": (
        "The peer comparison relies on the minimum number of peer buildings.",
        "تعتمد المقارنة على الحد الأدنى من عدد المباني المثيلة.",
    ),
    "marginal_peer_gap": (
        "The gap to peer buildings is marginal or the peer evidence strength is low.",
        "الفارق عن المباني المثيلة هامشي أو قوة دليل المقارنة منخفضة.",
    ),
    "ml_db_deviation_mismatch": (
        "The ML deviation differs noticeably from the deviation in the database.",
        "انحراف نموذج التعلم الآلي يختلف بوضوح عن الانحراف في قاعدة البيانات.",
    ),
    "ml_deviation_inconsistent": (
        "The ML input is internally inconsistent (deviation vs actual and expected).",
        "مدخلات نموذج التعلم الآلي غير متسقة داخلياً (الانحراف مقابل الفعلي والمتوقع).",
    ),
    "ml_expected_nonpositive": (
        "The expected consumption in the ML input is not positive.",
        "الاستهلاك المتوقع في مدخلات نموذج التعلم الآلي ليس موجباً.",
    ),
    "ml_no_excess": (
        "The ML input does not show consumption above the expected value.",
        "مدخلات نموذج التعلم الآلي لا تُظهر استهلاكاً أعلى من المتوقع.",
    ),
    "profile_unavailable": (
        "The building profile could not be retrieved.",
        "تعذر استرجاع الملف التعريفي للمبنى.",
    ),
    "profile_site_mismatch": (
        "The building profile reports a different site than the ML input.",
        "الملف التعريفي للمبنى يذكر موقعاً مختلفاً عن مدخلات نموذج التعلم الآلي.",
    ),
    "sudden_jump_under_weather_explanation": (
        "A sudden jump versus the previous reading sits uneasily with a purely weather-driven increase.",
        "القفزة المفاجئة مقارنة بالقراءة السابقة لا تنسجم تماماً مع زيادة سببها الطقس وحده.",
    ),
}

CONFLICT_TEXT: Dict[str, Tuple[str, str]] = {
    "weather_extreme_but_peers_isolated": (
        "Extreme weather would normally affect peer buildings too, yet only this building is elevated.",
        "الطقس المتطرف يؤثر عادةً على المباني المثيلة أيضاً، لكن هذا المبنى وحده مرتفع.",
    ),
    "weather_mild_but_peers_aligned": (
        "Peer buildings rose together with this building, but the weather does not explain it.",
        "ارتفعت المباني المثيلة مع هذا المبنى، لكن الطقس لا يفسر ذلك.",
    ),
    "peers_deviate_more_than_target": (
        "Peer buildings deviate more than the target building.",
        "المباني المثيلة تنحرف أكثر من المبنى المستهدف.",
    ),
}


# ----------------------------------------------------------------------------
# Signals
# ----------------------------------------------------------------------------
def to_float(value: Any) -> Optional[float]:
    """Return a finite float, or None for anything unusable (None, bool, NaN, text)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_ts(value: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


@dataclass
class EvidenceSignals:
    # time context
    timestamp_ok: bool = False
    # meter history
    history_prior_count: int = 0
    prev_kwh: Optional[float] = None
    prev_gap_hours: Optional[float] = None
    jump_vs_prev_pct: Optional[float] = None
    sudden_jump: bool = False
    # weather
    weather_present: bool = False
    weather_usable: bool = False
    temperature_c: Optional[float] = None
    extreme_weather: bool = False
    weather_signal: str = "UNKNOWN"      # EXTREME | MILD | UNKNOWN
    # peers
    peers_present: bool = False
    peers_usable: bool = False
    peers_count: int = 0
    peers_avg_pct: Optional[float] = None
    peer_strength: str = "LOW"
    peer_gap_pct: Optional[float] = None
    peer_tolerance: float = config.PEER_TOLERANCE_PCT
    peer_signal: str = "UNKNOWN"         # ISOLATED | MARGINAL | ALIGNED | PEERS_HIGHER | UNKNOWN
    peers_aligned: bool = False
    # follow-up evidence (collected only by conditional investigation)
    peer_persistence: str = "NOT_RUN"    # NOT_RUN | INCONCLUSIVE | PERSISTENT | NOT_PERSISTENT
    persistence_observations: int = 0
    weather_lookback: str = "NOT_RUN"    # NOT_RUN | INCONCLUSIVE | SUSTAINED_EXTREME | NOT_SUSTAINED
    lookback_observations: int = 0
    lookback_extreme_count: int = 0


def infer_tool_status(ev: Dict[str, Any]) -> Dict[str, str]:
    """Best-effort status when the caller did not record one (e.g. hand-made evidence)."""
    status: Dict[str, str] = {}
    for name in TOOL_NAMES:
        result = ev.get(name)
        if name not in ev:
            continue
        if isinstance(result, dict) and result.get("error") == "tool failed":
            status[name] = "exception"
        elif isinstance(result, dict) and result.get("note") == "tool failed":
            status[name] = "exception"
        elif isinstance(result, dict) and "error" in result:
            status[name] = "error"
        else:
            status[name] = "ok"
    return status


def _extreme(temp: float) -> bool:
    return temp >= config.EXTREME_HEAT_C or temp <= config.EXTREME_COLD_C


def _history_signals(ml: MLAnomalyOutput, ev: Dict[str, Any], s: EvidenceSignals) -> None:
    history = ev.get("get_meter_history")
    anomaly_dt = parse_ts(ml.timestamp)
    rows: List[Tuple[datetime, float]] = []
    if isinstance(history, list):
        for row in history:
            if not isinstance(row, dict) or row.get("timestamp") == ml.timestamp:
                continue
            kwh = to_float(row.get("actual_kwh"))
            when = parse_ts(row.get("timestamp"))
            if kwh is None or kwh <= 0 or when is None:
                continue
            if anomaly_dt is not None and when >= anomaly_dt:
                continue
            rows.append((when, kwh))
    rows.sort(key=lambda item: item[0])
    s.history_prior_count = len(rows)
    if not rows:
        return
    when, prev = rows[-1]
    s.prev_kwh = prev
    s.jump_vs_prev_pct = round((ml.actual_kwh - prev) / prev * 100, 1)
    if anomaly_dt is not None:
        s.prev_gap_hours = round((anomaly_dt - when).total_seconds() / 3600, 1)
    adjacent = s.prev_gap_hours is not None and s.prev_gap_hours <= config.MAX_ADJACENT_GAP_HOURS
    s.sudden_jump = bool(adjacent and s.jump_vs_prev_pct >= config.SUDDEN_JUMP_PCT)


def _weather_signals(ev: Dict[str, Any], s: EvidenceSignals) -> Optional[str]:
    """Fill weather fields. Returns a warning code when a value was rejected."""
    weather = ev.get("get_weather_context")
    raw = weather.get("air_temperature") if isinstance(weather, dict) else None
    if raw is None:
        return None
    s.weather_present = True
    temp = to_float(raw)
    low, high = config.PLAUSIBLE_TEMP_RANGE_C
    if temp is None or not (low <= temp <= high):
        return "weather_value_implausible"
    s.weather_usable = True
    s.temperature_c = temp
    s.extreme_weather = _extreme(temp)
    s.weather_signal = "EXTREME" if s.extreme_weather else "MILD"
    return None


def _peer_signals(ml: MLAnomalyOutput, ev: Dict[str, Any], s: EvidenceSignals) -> None:
    peers = ev.get("compare_peer_buildings")
    if not isinstance(peers, dict) or "error" in peers:
        return
    s.peers_present = True
    count = peers.get("compared_buildings_count", 0)
    s.peers_count = count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0
    avg = to_float(peers.get("peers_avg_deviation_pct"))
    strength = peers.get("evidence_strength", "LOW")
    s.peer_strength = strength if strength in ("LOW", "MODERATE", "HIGH") else "LOW"
    tolerance = to_float(peers.get("peer_tolerance_pct"))
    s.peer_tolerance = tolerance if tolerance is not None else config.PEER_TOLERANCE_PCT
    s.peers_avg_pct = avg
    if avg is None or s.peers_count < config.MIN_RELIABLE_PEERS:
        return
    s.peers_usable = True
    s.peer_gap_pct = round(ml.deviation_percentage - avg, 1)
    gap = s.peer_gap_pct
    s.peers_aligned = abs(gap) <= s.peer_tolerance
    if s.peers_aligned:
        s.peer_signal = "ALIGNED"
    elif gap < 0:
        s.peer_signal = "PEERS_HIGHER"
    elif s.peer_strength in ("MODERATE", "HIGH"):
        s.peer_signal = "ISOLATED"
    else:
        s.peer_signal = "MARGINAL"


def _followup_signals(ev: Dict[str, Any], s: EvidenceSignals) -> None:
    persistence = ev.get("peer_persistence")
    if isinstance(persistence, dict):
        gaps = []
        for obs in persistence.get("observations", []):
            target = to_float(obs.get("target_deviation_pct"))
            avg = to_float(obs.get("peers_avg_deviation_pct"))
            count = obs.get("compared_buildings_count", 0)
            if target is None or avg is None or not isinstance(count, int) or count < config.MIN_RELIABLE_PEERS:
                continue
            gaps.append(target - avg)
        s.persistence_observations = len(gaps)
        if len(gaps) < config.MIN_FOLLOWUP_OBSERVATIONS:
            s.peer_persistence = "INCONCLUSIVE"
        elif all(g > s.peer_tolerance for g in gaps):
            s.peer_persistence = "PERSISTENT"
        else:
            s.peer_persistence = "NOT_PERSISTENT"

    lookback = ev.get("weather_lookback")
    if isinstance(lookback, dict):
        temps = [t for t in (to_float(o.get("air_temperature")) for o in lookback.get("observations", []))
                 if t is not None and config.PLAUSIBLE_TEMP_RANGE_C[0] <= t <= config.PLAUSIBLE_TEMP_RANGE_C[1]]
        s.lookback_observations = len(temps)
        s.lookback_extreme_count = sum(1 for t in temps if _extreme(t))
        if len(temps) < config.MIN_FOLLOWUP_OBSERVATIONS:
            s.weather_lookback = "INCONCLUSIVE"
        elif s.lookback_extreme_count >= config.MIN_FOLLOWUP_OBSERVATIONS and s.lookback_extreme_count / len(temps) >= 0.5:
            s.weather_lookback = "SUSTAINED_EXTREME"
        else:
            s.weather_lookback = "NOT_SUSTAINED"


def extract_signals(ml: MLAnomalyOutput, ev: Dict[str, Any]) -> Tuple[EvidenceSignals, List[str]]:
    """Apply every threshold once. Returns the signals and any rejected-value warnings."""
    s = EvidenceSignals()
    rejected: List[str] = []
    s.timestamp_ok = parse_ts(ml.timestamp) is not None
    _history_signals(ml, ev, s)
    code = _weather_signals(ev, s)
    if code:
        rejected.append(code)
    _peer_signals(ml, ev, s)
    _followup_signals(ev, s)
    return s, rejected


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------
@dataclass
class EvidenceValidation:
    completeness: str = "INSUFFICIENT"       # COMPLETE | PARTIAL | INSUFFICIENT
    reliability: str = "LOW"                 # HIGH | MEDIUM | LOW
    consistency: str = "NOT_ASSESSABLE"      # CONSISTENT | CONFLICTING | NOT_ASSESSABLE
    missing_evidence: List[str] = field(default_factory=list)
    validation_warnings: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)            # unresolved
    resolved_conflicts: List[str] = field(default_factory=list)   # resolved by follow-up evidence
    failed_tools: List[str] = field(default_factory=list)
    can_classify: bool = False
    signals: EvidenceSignals = field(default_factory=EvidenceSignals)

    @property
    def available_sources(self) -> List[str]:
        """Evidence categories that are present and usable (valid explanation references)."""
        sources = ["ml_detection"]
        if self.signals.timestamp_ok:
            sources.append("time_context")
        if self.signals.history_prior_count:
            sources.append("meter_history")
        if self.signals.weather_usable:
            sources.append("weather")
        if self.signals.peers_usable:
            sources.append("peers")
        return sources


def validate_evidence(
    ml: MLAnomalyOutput,
    ev: Dict[str, Any],
    tool_status: Optional[Dict[str, str]] = None,
) -> EvidenceValidation:
    status = dict(tool_status) if tool_status else infer_tool_status(ev)
    s, rejected = extract_signals(ml, ev)
    v = EvidenceValidation(signals=s)
    warnings: List[str] = list(rejected)

    # ---- completeness -------------------------------------------------------
    if not s.timestamp_ok:
        v.missing_evidence.append("timestamp_unparseable")
    if s.history_prior_count == 0:
        v.missing_evidence.append("meter_history")
    if not s.weather_usable:
        v.missing_evidence.append("weather")
    if not s.peers_usable:
        v.missing_evidence.append("peers")
    decisive_missing = [m for m in v.missing_evidence if m in ("weather", "peers")]
    if decisive_missing:
        v.completeness = "INSUFFICIENT"
    elif v.missing_evidence:
        v.completeness = "PARTIAL"
    else:
        v.completeness = "COMPLETE"

    # ---- reliability --------------------------------------------------------
    v.failed_tools = [name for name in TOOL_NAMES if status.get(name) == "exception"]
    if v.failed_tools:
        warnings.append("tool_failed")
    if status.get("get_building_profile") in ("error", "exception"):
        warnings.append("profile_unavailable")
    else:
        profile = ev.get("get_building_profile")
        if isinstance(profile, dict) and profile.get("site_id") not in (None, ml.site_id):
            warnings.append("profile_site_mismatch")

    if 0 < s.history_prior_count < config.MIN_HISTORY_READINGS:
        warnings.append("history_short")
    if s.prev_gap_hours is not None and s.prev_gap_hours > config.MAX_ADJACENT_GAP_HOURS:
        warnings.append("history_not_adjacent")

    if s.peers_present and not s.peers_usable:
        warnings.append("peers_insufficient")
    elif s.peers_usable and s.peers_count == config.MIN_RELIABLE_PEERS:
        warnings.append("peers_minimum_count")
    if s.peer_signal == "MARGINAL":
        warnings.append("marginal_peer_gap")

    peers = ev.get("compare_peer_buildings")
    db_target = to_float(peers.get("target_deviation_pct")) if isinstance(peers, dict) else None
    if db_target is not None and abs(db_target - ml.deviation_percentage) > config.ML_DB_DEVIATION_TOLERANCE_PCT:
        warnings.append("ml_db_deviation_mismatch")

    if ml.expected_kwh <= 0:
        warnings.append("ml_expected_nonpositive")
    else:
        computed = (ml.actual_kwh - ml.expected_kwh) / ml.expected_kwh * 100
        if abs(computed - ml.deviation_percentage) > config.ML_INTERNAL_DEVIATION_TOLERANCE_PCT:
            warnings.append("ml_deviation_inconsistent")
    if ml.actual_kwh <= ml.expected_kwh or ml.excess_kwh <= 0:
        warnings.append("ml_no_excess")

    v.validation_warnings = list(dict.fromkeys(warnings))
    decisive_tool_failed = any(name in DECISIVE_TOOLS for name in v.failed_tools)
    if decisive_tool_failed or any(w in BLOCKING_WARNINGS for w in v.validation_warnings):
        v.reliability = "LOW"
    elif v.validation_warnings:
        v.reliability = "MEDIUM"
    else:
        v.reliability = "HIGH"

    v.can_classify = v.completeness != "INSUFFICIENT" and v.reliability != "LOW"

    # ---- consistency --------------------------------------------------------
    if not (s.weather_usable and s.peers_usable):
        v.consistency = "NOT_ASSESSABLE"
        return v

    conflicts: List[Tuple[str, bool]] = []   # (code, resolved)
    if s.weather_signal == "EXTREME" and s.peer_signal == "ISOLATED":
        conflicts.append(("weather_extreme_but_peers_isolated", s.peer_persistence == "PERSISTENT"))
    if s.weather_signal == "MILD" and s.peer_signal == "ALIGNED":
        conflicts.append(("weather_mild_but_peers_aligned", s.weather_lookback == "SUSTAINED_EXTREME"))
    if s.peer_signal == "PEERS_HIGHER":
        conflicts.append(("peers_deviate_more_than_target", False))
    v.conflicts = [code for code, resolved in conflicts if not resolved]
    v.resolved_conflicts = [code for code, resolved in conflicts if resolved]
    v.consistency = "CONFLICTING" if v.conflicts else "CONSISTENT"

    if s.weather_signal == "EXTREME" and s.peer_signal == "ALIGNED" and s.sudden_jump:
        v.validation_warnings.append("sudden_jump_under_weather_explanation")
    return v


def describe_quality(v: EvidenceValidation) -> Tuple[List[str], List[str]]:
    """Bilingual, human-readable warnings and unresolved conflicts."""
    en: List[str] = []
    ar: List[str] = []
    for code in v.validation_warnings:
        text = WARNING_TEXT.get(code)
        if text:
            en.append(text[0])
            ar.append(text[1])
    for code in v.conflicts:
        text = CONFLICT_TEXT.get(code)
        if text:
            en.append(text[0])
            ar.append(text[1])
    return en, ar


# ----------------------------------------------------------------------------
# LangGraph node
# ----------------------------------------------------------------------------
def evidence_validation_node(state: GreenOpsState) -> GreenOpsState:
    """Validate the evidence, then decide whether another investigation round is useful."""
    from .investigation import plan_followups   # local import: investigation -> state only

    ml = state["ml_data"]
    evidence = state["evidence"]
    status = state.get("tool_status") or infer_tool_status(evidence)
    log = state.get("investigation_log", [])
    rounds_done = state.get("investigation_round", 0)

    validation = validate_evidence(ml, evidence, status)
    planned = plan_followups(ml, evidence, validation, status, log)

    if planned and rounds_done >= config.MAX_INVESTIGATION_ROUNDS:
        return {"validation": validation, "pending_actions": [], "stop_reason": "max_rounds_reached"}
    if planned:
        return {"validation": validation, "pending_actions": planned, "stop_reason": None}
    if validation.can_classify and not validation.conflicts:
        reason = "evidence_sufficient"
    else:
        reason = "no_further_investigation_possible"
    return {"validation": validation, "pending_actions": [], "stop_reason": reason}
