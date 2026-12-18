"""Investigation node: collect database evidence without LLM calls."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

from shared.schemas import InvestigationStep, MLAnomalyOutput

from .state import GreenOpsState
from .tools import (
    compare_peer_buildings,
    get_building_profile,
    get_meter_history,
    get_weather_context,
)

logger = logging.getLogger("greenops_agents")


def _safe_call(
    tool_obj,
    args: Dict[str, Any],
    default: Any,
    max_attempts: int = None,
) -> Any:
    """Call a tool with configured retries and preserve final failure metadata."""
    from . import config

    attempts = max_attempts if max_attempts is not None else config.TOOL_RETRY_COUNT + 1
    last_error = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return tool_obj.invoke(args)
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Investigation tool %s failed (attempt %d/%d): %s",
                tool_obj.name, attempt, attempts, exc,
            )
    logger.error("Investigation tool %s failed after %d attempts", tool_obj.name, attempts)
    if isinstance(default, dict):
        return {**default, "tool_error": str(last_error)}
    return {"tool_error": str(last_error), "fallback": default}


def _is_error(result: Any) -> bool:
    return isinstance(result, dict) and ("error" in result or "tool_error" in result)


def collect_evidence(ml: MLAnomalyOutput, history_limit: int = None) -> Dict[str, Any]:
    """Collect independent evidence sources concurrently."""
    from . import config
    if history_limit is None:
        history_limit = config.INITIAL_HISTORY_LIMIT
    jobs = {
        "get_building_profile": (get_building_profile, {"building_id": ml.building_id}, {"error": "tool failed"}),
        "get_meter_history": (get_meter_history, {"building_id": ml.building_id, "timestamp": ml.timestamp, "limit": history_limit}, {"tool_error": "tool failed"}),
        "get_weather_context": (get_weather_context, {"site_id": ml.site_id, "timestamp": ml.timestamp}, {"air_temperature": None, "note": "tool failed"}),
        "compare_peer_buildings": (compare_peer_buildings, {"building_id": ml.building_id, "timestamp": ml.timestamp}, {"error": "tool failed"}),
    }
    results = {}
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="greenops-investigation") as executor:
        futures = {key: executor.submit(_safe_call, tool, args, default) for key, (tool, args, default) in jobs.items()}
        for key in jobs:
            results[key] = futures[key].result()
    return results


def retry_investigation_node(state: GreenOpsState) -> GreenOpsState:
    """Retry failed sources once; expand meter history when it is merely too short."""
    from . import config
    from .evidence_validation import validate_evidence
    ml = state["ml_data"]
    evidence = dict(state.get("evidence", {}))
    validation = validate_evidence(evidence)
    retryable = set(validation["retryable_tools"])
    if "get_meter_history" in validation["missing_evidence"]:
        retryable.add("get_meter_history")
    if "get_building_profile" in retryable:
        evidence["get_building_profile"] = _safe_call(get_building_profile, {"building_id": ml.building_id}, {"error": "tool failed"})
    if "get_meter_history" in retryable:
        evidence["get_meter_history"] = _safe_call(get_meter_history, {"building_id": ml.building_id, "timestamp": ml.timestamp, "limit": config.EXPANDED_HISTORY_LIMIT}, {"tool_error": "tool failed"})
    if "get_weather_context" in retryable:
        evidence["get_weather_context"] = _safe_call(get_weather_context, {"site_id": ml.site_id, "timestamp": ml.timestamp}, {"air_temperature": None})
    if "compare_peer_buildings" in retryable:
        evidence["compare_peer_buildings"] = _safe_call(compare_peer_buildings, {"building_id": ml.building_id, "timestamp": ml.timestamp}, {"error": "tool failed"})
    return {"evidence": evidence, "investigation_round": state.get("investigation_round", 0) + 1, "investigation_steps": build_steps(ml, evidence)}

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
    if isinstance(history, list) and history:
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
                f"لم تتوفر بيانات طقس للموقع "
                f"{ml.site_id} في وقت القراءة."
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
                f"{ml.site_id} تساوي {temp} درجة مئوية."
            ),
        )

    if avg_24 is not None:
        add(
            "24-Hour Weather Analysis",
            "get_weather_context",
            f"24-hour average temperature: {avg_24} C.",
            f"متوسط درجة الحرارة الخارجية خلال 24 ساعة: {avg_24} درجة مئوية.",
        )

    if avg_72 is not None:
        add(
            "72-Hour Weather Analysis",
            "get_weather_context",
            f"72-hour average temperature: {avg_72} C.",
            f"متوسط درجة الحرارة الخارجية خلال 72 ساعة: {avg_72} درجة مئوية.",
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


def investigation_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: collect evidence and build investigation steps."""

    ml = state["ml_data"]
    evidence = collect_evidence(ml)
    return {
        "evidence": evidence,
        "investigation_round": 0,
        "investigation_steps": build_steps(ml, evidence),
    }
