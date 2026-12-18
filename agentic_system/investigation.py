"""Investigation: evidence collection and deterministic, adaptive follow-up (NO LLM).

  initial_investigation  -> runs the four base tools in parallel.
  plan_followups         -> pure rules: given the validated evidence, which extra
                            investigation (if any) can still improve it?
  conditional_investigation -> executes the planned actions with the existing tools.

Follow-up actions use only the existing tools:
  retry:<tool>          a tool raised an exception (transient failure) - retried once.
  expand_meter_history  history was cut off by the row limit and is too thin to use.
  peer_persistence      extreme weather vs. an isolated excess: re-run the peer
                        comparison at earlier observations to see if the gap persists.
  weather_lookback      peers moved with the target but the weather looks mild:
                        read the weather at earlier observations (lagged HVAC load).
Missing weather / peer data for the anomaly timestamp has no alternative tool, so it
is reported as unrecoverable rather than papered over.
"""

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from shared.schemas import InvestigationStep, MLAnomalyOutput

from . import config
from .state import GreenOpsState
from .tools import (
    compare_peer_buildings,
    get_building_profile,
    get_meter_history,
    get_weather_context,
)
from .validation import (
    TOOL_NAMES,
    EvidenceValidation,
    extract_signals,
    parse_ts,
    to_float,
)

logger = logging.getLogger("greenops_agents")

_TOOLS = {
    "get_building_profile": get_building_profile,
    "get_meter_history": get_meter_history,
    "get_weather_context": get_weather_context,
    "compare_peer_buildings": compare_peer_buildings,
}


def _is_error(result: Any) -> bool:
    return isinstance(result, dict) and "error" in result


def _safe_call_status(tool_obj, args: Dict[str, Any], default: Any) -> Tuple[Any, str]:
    """Run one tool safely. Returns (result, status): ok | error | exception."""
    try:
        result = tool_obj.invoke(args)
    except Exception:
        logger.exception("Investigation tool %s failed", tool_obj.name)
        return default, "exception"
    return result, ("error" if _is_error(result) else "ok")


def _safe_call(tool_obj, args: Dict[str, Any], default: Any) -> Any:
    """Run one tool safely. A failed tool becomes missing evidence."""
    return _safe_call_status(tool_obj, args, default)[0]


def _jobs(ml: MLAnomalyOutput, history_limit: int) -> Dict[str, Tuple[Any, Dict[str, Any], Any]]:
    return {
        "get_building_profile": (
            get_building_profile,
            {"building_id": ml.building_id},
            {"error": "tool failed"},
        ),
        "get_meter_history": (
            get_meter_history,
            {"building_id": ml.building_id, "timestamp": ml.timestamp, "limit": history_limit},
            [],
        ),
        "get_weather_context": (
            get_weather_context,
            {"site_id": ml.site_id, "timestamp": ml.timestamp},
            {"air_temperature": None, "note": "tool failed"},
        ),
        "compare_peer_buildings": (
            compare_peer_buildings,
            {"building_id": ml.building_id, "timestamp": ml.timestamp},
            {"error": "tool failed"},
        ),
    }


def run_tools(
    ml: MLAnomalyOutput,
    names: Optional[List[str]] = None,
    history_limit: int = config.HISTORY_DEFAULT_LIMIT,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Run the selected base tools concurrently. Returns (results, statuses)."""
    jobs = {k: v for k, v in _jobs(ml, history_limit).items() if names is None or k in names}
    results: Dict[str, Any] = {}
    statuses: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="greenops-investigation") as executor:
        futures = {
            key: executor.submit(_safe_call_status, tool, args, default)
            for key, (tool, args, default) in jobs.items()
        }
        for key in jobs:                       # deterministic result ordering
            results[key], statuses[key] = futures[key].result()
    return results, statuses


def collect_evidence(ml: MLAnomalyOutput) -> Dict[str, Any]:
    """Collect independent evidence sources concurrently."""
    return run_tools(ml)[0]


def build_steps(
    ml: MLAnomalyOutput,
    ev: Dict[str, Any],
) -> List[InvestigationStep]:
    """Convert collected evidence into bilingual investigation steps."""

    profile = ev["get_building_profile"]
    history = ev["get_meter_history"]
    weather = ev["get_weather_context"]
    peers = ev["compare_peer_buildings"]

    steps: List[InvestigationStep] = []

    def add(name: str, tool: str, en: str, ar: str) -> None:
        steps.append(
            InvestigationStep(
                step_number=len(steps) + 1,
                step_name=name,
                tool_used=tool,
                summary_en=en,
                summary_ar=ar,
            )
        )

    # 1. ML detection
    add(
        "Anomaly Evaluated",
        "ml_anomaly_detector",
        (
            f"ML model flagged {ml.actual_kwh} kWh vs "
            f"{ml.expected_kwh} kWh expected "
            f"(+{ml.deviation_percentage}%, severity {ml.severity})."
        ),
        (
            f"رصد نموذج التعلم الآلي استهلاكًا قدره {ml.actual_kwh} "
            f"كيلوواط ساعة مقابل {ml.expected_kwh} متوقع "
            f"(نسبة الانحراف {ml.deviation_percentage}%، "
            f"مستوى الخطورة {ml.severity})."
        ),
    )

    # 2. Building profile
    if _is_error(profile):
        add(
            "Building Profile Retrieved",
            "get_building_profile",
            "Building not found in the database.",
            "تعذر استرجاع بيانات المبنى من قاعدة البيانات.",
        )
    else:
        add(
            "Building Profile Retrieved",
            "get_building_profile",
            (
                f"Building confirmed as {profile.get('sub_primaryspaceusage')} "
                f"at site '{profile.get('site_id')}' "
                f"({profile.get('sqm')} sqm)."
            ),
            (
                f"تم تأكيد نوع المبنى: {profile.get('sub_primaryspaceusage')} "
                f"في الموقع '{profile.get('site_id')}' "
                f"(المساحة {profile.get('sqm')} متر مربع)."
            ),
        )

    # 3. Meter history
    if history:
        add(
            "Historical Data Retrieved",
            "get_meter_history",
            (
                f"Retrieved {len(history)} recent hourly readings "
                f"for {ml.building_id}."
            ),
            (
                f"تمت مراجعة آخر {len(history)} قراءات "
                f"ساعة للمبنى {ml.building_id}."
            ),
        )
    else:
        add(
            "Historical Data Retrieved",
            "get_meter_history",
            "No historical readings were available for this building.",
            "لا توجد قراءات تاريخية متاحة لهذا المبنى.",
        )

    # 4. Weather
    temp = weather.get("air_temperature")
    avg_24 = weather.get("temperature_24h_avg")
    avg_72 = weather.get("temperature_72h_avg")

    if temp is None:
        add(
            "Weather Conditions Analyzed",
            "get_weather_context",
            (
                f"No weather record found for site '{ml.site_id}' "
                "at this time."
            ),
            (
                f"لا يوجد سجل طقس للموقع '{ml.site_id}' "
                "في هذا التوقيت."
            ),
        )
    else:
        add(
            "Weather Conditions Analyzed",
            "get_weather_context",
            (
                f"Outdoor temperature at site '{ml.site_id}' "
                f"was {temp} C."
            ),
            (
                f"كانت درجة الحرارة الخارجية في الموقع "
                f"'{ml.site_id}' {temp} درجة مئوية."
            ),
        )

    if avg_24 is not None:
        add(
            "24-Hour Weather Analysis",
            "get_weather_context",
            f"24-hour average temperature: {avg_24} C.",
            f"متوسط درجة الحرارة خلال 24 ساعة: {avg_24} درجة مئوية.",
        )

    if avg_72 is not None:
        add(
            "72-Hour Weather Analysis",
            "get_weather_context",
            f"72-hour average temperature: {avg_72} C.",
            f"متوسط درجة الحرارة خلال 72 ساعة: {avg_72} درجة مئوية.",
        )

    # 5. Peer benchmark
    if _is_error(peers):
        add(
            "Peer Building Benchmarking",
            "compare_peer_buildings",
            "Peer comparison unavailable because required evidence is missing.",
            "المقارنة مع المباني المماثلة غير متاحة بسبب نقص الأدلة المطلوبة.",
        )
    elif peers.get("compared_buildings_count", 0) == 0:
        add(
            "Peer Building Benchmarking",
            "compare_peer_buildings",
            "No comparable peer buildings reported data at this timestamp.",
            "لا توجد مبانٍ مماثلة لديها بيانات في هذا التوقيت.",
        )
    else:
        add(
            "Peer Building Benchmarking",
            "compare_peer_buildings",
            (
                f"Compared against {peers['compared_buildings_count']} "
                f"peer buildings "
                f"(avg peer deviation {peers['peers_avg_deviation_pct']}%, "
                f"evidence {peers['evidence_strength']})."
            ),
            (
                f"تمت المقارنة مع "
                f"{peers['compared_buildings_count']} مبانٍ مماثلة "
                f"(متوسط انحراف المباني المماثلة "
                f"{peers['peers_avg_deviation_pct']}%، "
                f"قوة الدليل {peers['evidence_strength']})."
            ),
        )

    return steps


# ----------------------------------------------------------------------------
# Adaptive follow-up
# ----------------------------------------------------------------------------
def prior_timestamps(ml: MLAnomalyOutput, history: Any) -> List[str]:
    """Distinct earlier observation times close enough to be comparable, newest first."""
    anomaly_dt = parse_ts(ml.timestamp)
    if anomaly_dt is None or not isinstance(history, list):
        return []
    found: Dict[str, Any] = {}
    for row in history:
        if not isinstance(row, dict):
            continue
        when = parse_ts(row.get("timestamp"))
        if when is None or when >= anomaly_dt:
            continue
        if (anomaly_dt - when).total_seconds() / 3600 > config.FOLLOWUP_MAX_LOOKBACK_HOURS:
            continue
        found[str(row["timestamp"])] = when
    ordered = sorted(found, key=lambda ts: found[ts], reverse=True)
    return ordered[: config.FOLLOWUP_LOOKBACK_POINTS]


def plan_followups(
    ml: MLAnomalyOutput,
    ev: Dict[str, Any],
    v: EvidenceValidation,
    status: Dict[str, str],
    log: List[Dict[str, Any]],
) -> List[str]:
    """Deterministic rules: the follow-up actions that could still improve the evidence."""
    done = Counter(entry["action"] for entry in log)
    actions: List[str] = []

    # 1. Transient tool failures are worth one retry; "no data" answers are not.
    for tool in TOOL_NAMES:
        if status.get(tool) == "exception" and done[f"retry:{tool}"] < config.TOOL_RETRY_LIMIT:
            actions.append(f"retry:{tool}")

    # 2. History that is thin AND was truncated by the row limit may exist beyond it.
    history = ev.get("get_meter_history")
    thin = (
        "meter_history" in v.missing_evidence
        or "history_short" in v.validation_warnings
        or "history_not_adjacent" in v.validation_warnings
    )
    if (
        thin
        and status.get("get_meter_history") == "ok"
        and isinstance(history, list)
        and len(history) >= config.HISTORY_DEFAULT_LIMIT
        and done["expand_meter_history"] == 0
    ):
        actions.append("expand_meter_history")

    # 3. Contradictions: only investigate when earlier observations exist to compare.
    comparable = len(prior_timestamps(ml, history)) >= config.MIN_FOLLOWUP_OBSERVATIONS
    s = v.signals
    if (
        "weather_extreme_but_peers_isolated" in v.conflicts
        and s.peer_persistence == "NOT_RUN"
        and comparable
    ):
        actions.append("peer_persistence")
    if (
        "weather_mild_but_peers_aligned" in v.conflicts
        and s.weather_lookback == "NOT_RUN"
        and comparable
    ):
        actions.append("weather_lookback")
    return actions


def _execute_action(action: str, ml: MLAnomalyOutput, ev: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Run one follow-up action. Returns (evidence updates, tool-status updates)."""
    kind, _, tool = action.partition(":")

    if kind == "retry":
        results, statuses = run_tools(ml, [tool])
        return {tool: results[tool]}, statuses

    if action == "expand_meter_history":
        results, statuses = run_tools(ml, ["get_meter_history"], config.HISTORY_EXPANDED_LIMIT)
        return {"get_meter_history": results["get_meter_history"]}, statuses

    stamps = prior_timestamps(ml, ev.get("get_meter_history"))
    observations: List[Dict[str, Any]] = []

    if action == "peer_persistence":
        for ts in stamps:
            res, st = _safe_call_status(
                compare_peer_buildings,
                {"building_id": ml.building_id, "timestamp": ts},
                {"error": "tool failed"},
            )
            if st == "ok":
                observations.append({
                    "timestamp": ts,
                    "target_deviation_pct": res.get("target_deviation_pct"),
                    "peers_avg_deviation_pct": res.get("peers_avg_deviation_pct"),
                    "compared_buildings_count": res.get("compared_buildings_count", 0),
                })
        return {"peer_persistence": {"observations": observations}}, {}

    if action == "weather_lookback":
        for ts in stamps:
            res, st = _safe_call_status(
                get_weather_context,
                {"site_id": ml.site_id, "timestamp": ts},
                {"air_temperature": None},
            )
            if st == "ok":
                observations.append({"timestamp": ts, "air_temperature": res.get("air_temperature")})
        return {"weather_lookback": {"observations": observations}}, {}

    raise ValueError(f"Unknown follow-up action: {action}")


_PERSISTENCE_TEXT = {
    "PERSISTENT": ("the building stayed above its peers", "بقي المبنى أعلى من المباني المثيلة"),
    "NOT_PERSISTENT": ("the gap to peers did not persist", "لم يستمر الفارق عن المباني المثيلة"),
    "INCONCLUSIVE": ("there were too few comparable observations", "عدد الملاحظات القابلة للمقارنة غير كافٍ"),
}
_LOOKBACK_TEXT = {
    "SUSTAINED_EXTREME": ("extreme temperatures were sustained in the preceding hours",
                          "استمرت درجات الحرارة المتطرفة خلال الساعات السابقة"),
    "NOT_SUSTAINED": ("extreme temperatures were not sustained in the preceding hours",
                      "لم تستمر درجات الحرارة المتطرفة خلال الساعات السابقة"),
    "INCONCLUSIVE": ("there were too few weather observations", "عدد ملاحظات الطقس غير كافٍ"),
}


def _log_entry(action: str, rnd: int, ml: MLAnomalyOutput, ev: Dict[str, Any], status: Dict[str, str]) -> Dict[str, Any]:
    """Audit-trail entry (bilingual) describing what a follow-up action found."""
    signals, _ = extract_signals(ml, ev)
    kind, _, tool = action.partition(":")

    if kind == "retry":
        ok = status.get(tool) == "ok"
        en = f"Retried {tool} after a failure: " + ("it recovered." if ok else "it is still failing.")
        ar = f"أُعيدت محاولة تشغيل {tool} بعد فشلها: " + ("نجحت." if ok else "ما زالت تفشل.")
        return {"round": rnd, "action": action, "tool": tool, "outcome": "recovered" if ok else "failed",
                "step_name": "Follow-up: Tool Retried", "summary_en": en, "summary_ar": ar}

    if action == "expand_meter_history":
        n = len(ev.get("get_meter_history") or [])
        return {"round": rnd, "action": action, "tool": "get_meter_history", "outcome": f"{n}_rows",
                "step_name": "Follow-up: Meter History Expanded",
                "summary_en": f"Re-queried meter history with a larger window ({n} readings returned).",
                "summary_ar": f"أُعيد استعلام السجل التاريخي بنافذة أكبر (تم استرجاع {n} قراءة)."}

    if action == "peer_persistence":
        key = signals.peer_persistence
        en_o, ar_o = _PERSISTENCE_TEXT[key]
        n = signals.persistence_observations
        return {"round": rnd, "action": action, "tool": "compare_peer_buildings", "outcome": key,
                "step_name": "Follow-up: Peer Gap Persistence",
                "summary_en": f"Extreme weather conflicted with an isolated excess; re-checked {n} earlier observations: {en_o}.",
                "summary_ar": f"تعارض الطقس المتطرف مع زيادة منفردة؛ تمت مراجعة {n} ملاحظات سابقة: {ar_o}."}

    key = signals.weather_lookback
    en_o, ar_o = _LOOKBACK_TEXT[key]
    n = signals.lookback_observations
    return {"round": rnd, "action": action, "tool": "get_weather_context", "outcome": key,
            "step_name": "Follow-up: Weather Lookback",
            "summary_en": f"Peers rose with the building but the current weather is mild; checked {n} earlier observations: {en_o}.",
            "summary_ar": f"ارتفعت المباني المثيلة مع المبنى لكن الطقس الحالي معتدل؛ تمت مراجعة {n} ملاحظات سابقة: {ar_o}."}


def build_followup_steps(log: List[Dict[str, Any]], first_number: int) -> List[InvestigationStep]:
    return [
        InvestigationStep(
            step_number=first_number + i,
            step_name=entry["step_name"],
            tool_used=entry["tool"],
            summary_en=entry["summary_en"],
            summary_ar=entry["summary_ar"],
        )
        for i, entry in enumerate(log)
    ]


# ----------------------------------------------------------------------------
# LangGraph nodes
# ----------------------------------------------------------------------------
def initial_investigation_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: run the four base tools and build the base investigation steps."""
    ml = state["ml_data"]
    evidence, status = run_tools(ml)
    return {
        "evidence": evidence,
        "tool_status": status,
        "investigation_steps": build_steps(ml, evidence),
        "investigation_log": [],
        "investigation_round": 0,
    }


# Backwards-compatible name used by earlier code and tests.
investigation_node = initial_investigation_node


def conditional_investigation_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: execute the follow-up actions planned by the validator."""
    ml = state["ml_data"]
    evidence = dict(state["evidence"])
    status = dict(state.get("tool_status", {}))
    log = list(state.get("investigation_log", []))
    rnd = state.get("investigation_round", 0) + 1
    actions = list(state.get("pending_actions", []))

    snapshot = dict(evidence)
    with ThreadPoolExecutor(max_workers=max(1, len(actions)), thread_name_prefix="greenops-followup") as ex:
        futures = {a: ex.submit(_execute_action, a, ml, snapshot) for a in actions}
        outcomes = {a: futures[a].result() for a in actions}   # fixed order

    for action in actions:
        updates, statuses = outcomes[action]
        evidence.update(updates)
        status.update(statuses)
    new_entries = [_log_entry(a, rnd, ml, evidence, status) for a in actions]
    log.extend(new_entries)

    base = build_steps(ml, evidence)      # rebuilt: a successful retry must not leave stale text
    steps = base + build_followup_steps(log, len(base) + 1)
    return {
        "evidence": evidence,
        "tool_status": status,
        "investigation_log": log,
        "investigation_round": rnd,
        "investigation_steps": steps,
        "pending_actions": [],
    }
