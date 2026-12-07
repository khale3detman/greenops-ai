"""Run from the repo root:  python -m pytest agentic_system/tests -q"""
from agentic_system.tools import (
    ALL_TOOLS,
    compare_peer_buildings,
    get_building_profile,
    get_meter_history,
    get_weather_context,
)

BUILDING = "Rat_education_Denise"
SITE = "Rat"
TS = "2017-07-15 02:00:00"


def test_four_tools_registered():
    assert [t.name for t in ALL_TOOLS] == [
        "get_building_profile", "get_meter_history", "get_weather_context", "compare_peer_buildings",
    ]


def test_building_profile():
    result = get_building_profile.invoke({"building_id": BUILDING})
    assert result["site_id"] == SITE
    assert result["sub_primaryspaceusage"] == "College Laboratory"


def test_building_profile_unknown_building_returns_error_dict():
    result = get_building_profile.invoke({"building_id": "does_not_exist"})
    assert "error" in result


def test_meter_history_ends_at_anomaly_time():
    rows = get_meter_history.invoke({"building_id": BUILDING, "timestamp": TS})
    assert len(rows) >= 1
    assert rows[-1]["timestamp"] == TS


def test_weather_context():
    result = get_weather_context.invoke({"site_id": SITE, "timestamp": TS})
    assert result["air_temperature"] is not None


def test_weather_missing_record_does_not_crash():
    result = get_weather_context.invoke({"site_id": SITE, "timestamp": "2030-01-01 00:00:00"})
    assert result["air_temperature"] is None


def test_peer_comparison():
    result = compare_peer_buildings.invoke({"building_id": BUILDING, "timestamp": TS})
    assert result["compared_buildings_count"] == 2
    assert result["evidence_strength"] in {"LOW", "MODERATE", "HIGH"}