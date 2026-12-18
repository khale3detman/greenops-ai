"""
السيناريوهات الأربعة محسوبة من shared/greenops.db (قراءات BDG2 الحقيقية) وقت تشغيل السيرفر.
تغطي 4 حالات مختلفة: هدر ليلي، ذروة موسمية مبررة، قفزة نهارية في مبنى آخر، وحالة أدلة ناقصة (تقييم مبدئي).
"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from backend.db_tools import get_building_profile, get_meter_history
from shared.schemas import GreenOpsAnalysisResponse, MLAnomalyOutput

# (id, building, timestamp, title_en, title_ar)
CASES = [
    (
        "scenario_01",
        "Rat_education_Lee",
        "2017-05-24 02:00:00",
        "Scenario 01: Nighttime operational waste (Lee)",
        "السيناريو 01: هدر تشغيلي ليلي (مبنى Lee)",
    ),
    (
        "scenario_02",
        "Rat_education_Kathryn",
        "2017-06-12 14:00:00",
        "Scenario 02: Justified hot-day peak — no false alarm (Kathryn)",
        "السيناريو 02: ذروة حر مبررة — بدون إنذار كاذب (مبنى Kathryn)",
    ),
    (
        "scenario_03",
        "Rat_education_Theo",
        "2016-09-25 14:00:00",
        "Scenario 03: Sudden daytime load spike (Theo)",
        "السيناريو 03: قفزة استهلاك نهارية مفاجئة (مبنى Theo)",
    ),
    (
        "scenario_04",
        "Rat_education_Kathryn",
        "2016-07-09 15:00:00",
        "Scenario 04: Preliminary assessment — missing weather data (Kathryn)",
        "السيناريو 04: تقييم مبدئي — بيانات الطقس ناقصة (مبنى Kathryn)",
    ),
]


def _severity(deviation: float) -> str:
    return "High" if deviation >= 50 else "Medium" if deviation >= 30 else "Low"


def _reading(building_id: str, timestamp: str) -> dict:
    history = get_meter_history(building_id, timestamp, limit=1)
    if not history or history[-1]["timestamp"] != timestamp:
        raise RuntimeError(f"No reading for {building_id} at {timestamp}")
    return history[-1]


def _build(case) -> GreenOpsAnalysisResponse:
    """Build each demo scenario through the deterministic agentic pipeline."""
    sid, bid, ts, _, _ = case
    profile = get_building_profile(bid)
    reading = _reading(bid, ts)

    actual = round(reading["actual_kwh"], 1)
    expected = round(reading["expected_kwh"], 1)
    excess = round(actual - expected, 1)
    dev = round((reading["actual_kwh"] / reading["expected_kwh"] - 1) * 100, 1)

    ml = MLAnomalyOutput(
        building_id=bid,
        site_id=profile["site_id"],
        sub_primaryspaceusage=profile["sub_primaryspaceusage"],
        sqm=profile["sqm"],
        timestamp=ts,
        actual_kwh=actual,
        expected_kwh=expected,
        excess_kwh=excess,
        deviation_percentage=dev,
        severity=_severity(dev),
    )

    from agentic_system import config as agent_config
    from agentic_system.analysis import final_decision_node
    from agentic_system.investigation import (
        conditional_investigation_node,
        initial_investigation_node,
    )
    from agentic_system.reporting import finalize, output_validation_node
    from agentic_system.validation import evidence_validation_node

    state: dict = {"ml_data": ml}
    state.update(initial_investigation_node(state))
    state.update(evidence_validation_node(state))

    max_rounds = max(0, int(agent_config.MAX_INVESTIGATION_ROUNDS))
    for _ in range(max_rounds):
        if not state.get("pending_actions"):
            break
        state.update(conditional_investigation_node(state))
        state.update(evidence_validation_node(state))

    state.update(final_decision_node(state))

    response = finalize(
        None,
        ml,
        state["investigation_steps"],
        state["peer_benchmark"],
        state["analysis"],
    )
    state["final_response"] = response
    out_check = output_validation_node(state)
    if out_check.get("final_response") is not None:
        response = out_check["final_response"]

    if response.anomaly_type == "UNCERTAIN" or response.executive_summary_en.startswith("PRELIMINARY ASSESSMENT"):
        response.assessment_status = "PRELIMINARY"
        response.anomaly_type = None

    response.scenario_id = sid
    response.from_cache = True
    return response


PRECOMPUTED_RESPONSES: dict[str, GreenOpsAnalysisResponse] = {case[0]: _build(case) for case in CASES}


def _catalog_entry(case):
    result = PRECOMPUTED_RESPONSES[case[0]]
    d = result.ml_detection
    return {
        "scenario_id": case[0],
        "title_en": case[3],
        "title_ar": case[4],
        "description_en": f"{d.actual_kwh} kWh vs {d.expected_kwh} expected ({d.deviation_percentage:+}%) "
                          f"at {d.timestamp[:16]}.",
        "description_ar": f"{d.actual_kwh} ك.و.س مقابل {d.expected_kwh} متوقع "
                          f"({d.deviation_percentage:+}%) بتاريخ {d.timestamp[:16]}.",
    }


SCENARIOS_CATALOG = [_catalog_entry(case) for case in CASES]
