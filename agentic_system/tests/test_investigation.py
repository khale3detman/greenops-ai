"""Run from the repo root:  python -m pytest agentic_system/tests -q"""
from backend import db_tools
from shared.schemas import MLAnomalyOutput

from agentic_system.investigation import build_steps, collect_evidence, investigation_node

ML = MLAnomalyOutput(
    building_id="Rat_education_Denise", site_id="Rat", sub_primaryspaceusage="College Laboratory",
    sqm=4500.0, timestamp="2017-07-15 02:00:00", actual_kwh=450.0, expected_kwh=280.0,
    excess_kwh=170.0, deviation_percentage=60.7, severity="High",
)


def test_collect_evidence_has_all_four_tools():
    ev = collect_evidence(ML)
    assert list(ev) == [
        "get_building_profile", "get_meter_history", "get_weather_context", "compare_peer_buildings",
    ]
    assert ev["get_building_profile"]["site_id"] == "Rat"
    assert ev["compare_peer_buildings"]["compared_buildings_count"] == 2


def test_steps_are_numbered_and_bilingual():
    steps = investigation_node({"ml_data": ML})["investigation_steps"]
    assert [s.step_number for s in steps] == [1, 2, 3, 4, 5]
    assert [s.tool_used for s in steps] == [
        "ml_anomaly_detector", "get_building_profile", "get_meter_history",
        "get_weather_context", "compare_peer_buildings",
    ]
    assert all(s.summary_en.strip() and s.summary_ar.strip() for s in steps)


def test_unknown_building_is_reported_not_crashed():
    ml = ML.model_copy(update={"building_id": "Nope", "timestamp": "2030-01-01 00:00:00"})
    steps = build_steps(ml, collect_evidence(ml))
    assert len(steps) == 5
    assert "not found" in steps[1].summary_en
    assert "No historical" in steps[2].summary_en


def test_a_failing_tool_does_not_stop_the_pipeline(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("db down")
    monkeypatch.setattr(db_tools, "get_weather_context", boom)
    steps = investigation_node({"ml_data": ML})["investigation_steps"]
    assert len(steps) == 5
    assert "No weather record" in steps[3].summary_en