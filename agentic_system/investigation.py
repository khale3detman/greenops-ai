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


def _safe_call(tool_obj, args: Dict[str, Any], default: Any) -> Any:
    """Run one tool safely. A failed tool becomes missing evidence."""
    try:
        return tool_obj.invoke(args)
    except Exception as exc:
        logger.exception("Investigation tool %s failed", tool_obj.name)
        return default


def _is_error(result: Any) -> bool:
    return isinstance(result, dict) and "error" in result


def collect_evidence(ml: MLAnomalyOutput) -> Dict[str, Any]:
    """Collect independent evidence sources concurrently."""

    jobs = {
        "get_building_profile": (
            get_building_profile,
            {"building_id": ml.building_id},
            {"error": "tool failed"},
        ),
        "get_meter_history": (
            get_meter_history,
            {
                "building_id": ml.building_id,
                "timestamp": ml.timestamp,
            },
            [],
        ),
        "get_weather_context": (
            get_weather_context,
            {
                "site_id": ml.site_id,
                "timestamp": ml.timestamp,
            },
            {"air_temperature": None, "note": "tool failed"},
        ),
        "compare_peer_buildings": (
            compare_peer_buildings,
            {
                "building_id": ml.building_id,
                "timestamp": ml.timestamp,
            },
            {"error": "tool failed"},
        ),
    }

    results = {}

    with ThreadPoolExecutor(
        max_workers=4,
        thread_name_prefix="greenops-investigation",
    ) as executor:
        futures = {
            key: executor.submit(_safe_call, tool, args, default)
            for key, (tool, args, default) in jobs.items()
        }

        # Preserve deterministic result ordering.
        for key in jobs:
            results[key] = futures[key].result()

    return results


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
                f"?? ???? ??? ??? ?????? '{ml.site_id}' "
                "?? ??? ???????."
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
                f"???? ???? ??????? ???????? ?? ?????? "
                f"'{ml.site_id}' ????? {temp} ???? ?????."
            ),
        )

    if avg_24 is not None:
        add(
            "24-Hour Weather Analysis",
            "get_weather_context",
            f"24-hour average temperature: {avg_24} C.",
            f"????? ???? ??????? ???? 24 ????: {avg_24} ???? ?????.",
        )

    if avg_72 is not None:
        add(
            "72-Hour Weather Analysis",
            "get_weather_context",
            f"72-hour average temperature: {avg_72} C.",
            f"????? ???? ??????? ???? 72 ????: {avg_72} ???? ?????.",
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
        "investigation_steps": build_steps(ml, evidence),
    }
