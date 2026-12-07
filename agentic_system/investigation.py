"""Investigation Agent (node 1 of the workflow).

Collects evidence with the 4 database tools in a FIXED order and records every step
in Arabic and English. It makes ZERO LLM calls: the tools are independent and
deterministic, so an LLM here would only add cost and latency.

A failing tool never stops the pipeline: it is recorded as missing evidence.
"""
import logging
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


def _safe_call(tool_obj, args: Dict[str, Any], default: Any) -> Any:
    """Run a tool; on any failure log it and return `default` instead of crashing."""
    try:
        return tool_obj.invoke(args)
    except Exception as exc:  # noqa: BLE001 - evidence gathering must not crash the pipeline
        logger.warning("Tool %s failed: %s", tool_obj.name, exc)
        return default


def _is_error(result: Any) -> bool:
    return isinstance(result, dict) and "error" in result


def collect_evidence(ml: MLAnomalyOutput) -> Dict[str, Any]:
    """Call the four tools in order: profile -> history -> weather -> peers."""
    return {
        "get_building_profile": _safe_call(
            get_building_profile, {"building_id": ml.building_id}, {"error": "tool failed"}),
        "get_meter_history": _safe_call(
            get_meter_history, {"building_id": ml.building_id, "timestamp": ml.timestamp}, []),
        "get_weather_context": _safe_call(
            get_weather_context, {"site_id": ml.site_id, "timestamp": ml.timestamp},
            {"air_temperature": None, "note": "tool failed"}),
        "compare_peer_buildings": _safe_call(
            compare_peer_buildings, {"building_id": ml.building_id, "timestamp": ml.timestamp},
            {"error": "tool failed"}),
    }


def build_steps(ml: MLAnomalyOutput, ev: Dict[str, Any]) -> List[InvestigationStep]:
    """Turn raw evidence into bilingual investigation steps (no LLM)."""
    profile = ev["get_building_profile"]
    history = ev["get_meter_history"]
    weather = ev["get_weather_context"]
    peers = ev["compare_peer_buildings"]
    steps: List[InvestigationStep] = []

    def add(name: str, tool: str, en: str, ar: str) -> None:
        steps.append(InvestigationStep(
            step_number=len(steps) + 1, step_name=name, tool_used=tool,
            summary_en=en, summary_ar=ar))

    # 1) the ML detection itself
    add("Anomaly Evaluated", "ml_anomaly_detector",
        f"ML model flagged {ml.actual_kwh} kWh vs {ml.expected_kwh} kWh expected "
        f"(+{ml.deviation_percentage}%, severity {ml.severity}).",
        f"رصد نموذج التعلم الآلي استهلاكاً {ml.actual_kwh} كيلوواط/ساعة مقابل {ml.expected_kwh} متوقع "
        f"(+{ml.deviation_percentage}%، الخطورة {ml.severity}).")

    # 2) building profile
    if _is_error(profile):
        add("Building Profile Retrieved", "get_building_profile",
            "Building profile not found in the database; ML-provided metadata was used.",
            "لم يتم العثور على ملف المبنى في قاعدة البيانات؛ تم استخدام البيانات الوصفية القادمة من النموذج.")
    else:
        add("Building Profile Retrieved", "get_building_profile",
            f"Building confirmed as {profile.get('sub_primaryspaceusage')} at site "
            f"'{profile.get('site_id')}' ({profile.get('sqm')} sqm).",
            f"تم تأكيد المبنى كـ {profile.get('sub_primaryspaceusage')} في الموقع "
            f"'{profile.get('site_id')}' (المساحة {profile.get('sqm')} م²).")

    # 3) meter history
    if history:
        add("Historical Data Retrieved", "get_meter_history",
            f"Retrieved {len(history)} recent hourly readings for {ml.building_id}.",
            f"تمت مراجعة آخر {len(history)} قراءات ساعية للمبنى {ml.building_id}.")
    else:
        add("Historical Data Retrieved", "get_meter_history",
            "No historical readings were available for this building.",
            "لا توجد قراءات تاريخية متاحة لهذا المبنى.")

    # 4) weather
    temp = weather.get("air_temperature")
    if temp is None:
        add("Weather Conditions Analyzed", "get_weather_context",
            f"No weather record found for site '{ml.site_id}' at this time.",
            f"لا يوجد سجل طقس للموقع '{ml.site_id}' في هذا التوقيت.")
    else:
        add("Weather Conditions Analyzed", "get_weather_context",
            f"Outdoor temperature at site '{ml.site_id}' was {temp}°C.",
            f"درجة الحرارة الخارجية في الموقع '{ml.site_id}' كانت {temp}°م.")

    # 5) peer benchmark
    if _is_error(peers):
        add("Peer Building Benchmarking", "compare_peer_buildings",
            "Peer comparison unavailable (target reading missing for this timestamp).",
            "المقارنة مع المباني المثيلة غير متاحة (قراءة المبنى غير موجودة لهذا التوقيت).")
    elif peers.get("compared_buildings_count", 0) == 0:
        add("Peer Building Benchmarking", "compare_peer_buildings",
            "No comparable peer buildings reported data at this timestamp.",
            "لا توجد مبانٍ مثيلة لديها بيانات في هذا التوقيت.")
    else:
        add("Peer Building Benchmarking", "compare_peer_buildings",
            f"Compared against {peers['compared_buildings_count']} peer buildings "
            f"(avg peer deviation {peers['peers_avg_deviation_pct']}%, "
            f"evidence {peers['evidence_strength']}).",
            f"تمت المقارنة مع {peers['compared_buildings_count']} مبانٍ مثيلة "
            f"(متوسط انحراف المثيلة {peers['peers_avg_deviation_pct']}%، "
            f"قوة الدليل {peers['evidence_strength']}).")
    return steps


def investigation_node(state: GreenOpsState) -> GreenOpsState:
    """LangGraph node: reads `ml_data`, writes `evidence` and `investigation_steps`."""
    ml = state["ml_data"]
    evidence = collect_evidence(ml)
    return {"evidence": evidence, "investigation_steps": build_steps(ml, evidence)}