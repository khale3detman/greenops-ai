"""Evidence Validation Layer: completeness, reliability and consistency are judged independently.
Synthetic evidence only."""
from agentic_system.validation import validate_evidence
from agentic_system.tests.mock_world import TS, hour, history_rows, make_ml, peer_result

ML = make_ml()
PROFILE = {"building_id": "B1_lab", "site_id": "S1", "sub_primaryspaceusage": "Laboratory", "sqm": 1000.0}


def ev(weather=21.0, peers=(50.0, 5.0, 3), history=None, profile=PROFILE):
    return {
        "get_building_profile": profile,
        "get_meter_history": history_rows() if history is None else history,
        "get_weather_context": {"air_temperature": weather},
        "compare_peer_buildings": peer_result(*peers[:2], count=peers[2]) if peers else {"error": "x"},
    }


def test_complete_reliable_consistent_evidence():
    v = validate_evidence(ML, ev(), {"get_building_profile": "ok", "get_meter_history": "ok",
                                     "get_weather_context": "ok", "compare_peer_buildings": "ok"})
    assert (v.completeness, v.consistency, v.can_classify) == ("COMPLETE", "CONSISTENT", True)
    assert v.missing_evidence == [] and v.reliability in ("HIGH", "MEDIUM")


def test_missing_weather_is_insufficient_and_cannot_classify():
    v = validate_evidence(ML, ev(weather=None))
    assert v.completeness == "INSUFFICIENT" and "weather" in v.missing_evidence
    assert not v.can_classify and v.consistency == "NOT_ASSESSABLE"


def test_missing_history_only_is_partial_and_still_classifiable():
    v = validate_evidence(ML, ev(history=[]))
    assert v.completeness == "PARTIAL" and v.can_classify and "meter_history" in v.missing_evidence


def test_single_peer_is_not_reliable_evidence():
    v = validate_evidence(ML, ev(peers=(50.0, 5.0, 1)))
    assert "peers" in v.missing_evidence and "peers_insufficient" in v.validation_warnings
    assert not v.can_classify


def test_aligned_peers_are_reliable_even_though_tool_strength_is_low():
    # The DB tool labels peers that move WITH the target as LOW strength; that is a signal, not unreliability.
    v = validate_evidence(ML, ev(weather=38.0, peers=(50.0, 48.0, 3)))
    assert v.signals.peers_usable and v.signals.peer_signal == "ALIGNED" and v.can_classify


def test_implausible_temperature_is_rejected_not_trusted():
    v = validate_evidence(ML, ev(weather=999.0))
    assert "weather" in v.missing_evidence and "weather_value_implausible" in v.validation_warnings


def test_failed_decisive_tool_makes_reliability_low():
    v = validate_evidence(ML, ev(weather=None), {"get_weather_context": "exception"})
    assert v.reliability == "LOW" and v.failed_tools == ["get_weather_context"]
    assert "tool_failed" in v.validation_warnings


def test_failed_non_decisive_tool_is_only_a_warning():
    v = validate_evidence(ML, ev(profile={"error": "tool failed"}), {"get_building_profile": "exception"})
    assert v.reliability == "MEDIUM" and v.can_classify


def test_ml_input_without_excess_blocks_classification():
    bad = make_ml(actual_kwh=90.0, expected_kwh=100.0, excess_kwh=-10.0, deviation_percentage=-10.0)
    v = validate_evidence(bad, ev())
    assert "ml_no_excess" in v.validation_warnings and v.reliability == "LOW" and not v.can_classify


def test_inconsistent_ml_deviation_is_flagged():
    v = validate_evidence(make_ml(deviation_percentage=80.0), ev())
    assert "ml_deviation_inconsistent" in v.validation_warnings


def test_ml_and_database_deviation_mismatch_is_flagged():
    v = validate_evidence(ML, ev(peers=(20.0, 5.0, 3)))
    assert "ml_db_deviation_mismatch" in v.validation_warnings


def test_previous_reading_far_in_time_is_not_treated_as_adjacent():
    old = [{"timestamp": "2020-06-20 10:00:00", "actual_kwh": 100.0}] * 1
    v = validate_evidence(ML, ev(history=old + [{"timestamp": TS, "actual_kwh": 150.0}]))
    assert "history_not_adjacent" in v.validation_warnings and not v.signals.sudden_jump


def test_conflict_extreme_weather_but_isolated_peers():
    v = validate_evidence(ML, ev(weather=38.0, peers=(50.0, 5.0, 3)))
    assert v.consistency == "CONFLICTING" and v.conflicts == ["weather_extreme_but_peers_isolated"]


def test_conflict_mild_weather_but_aligned_peers():
    v = validate_evidence(ML, ev(weather=21.0, peers=(50.0, 48.0, 3)))
    assert v.conflicts == ["weather_mild_but_peers_aligned"]


def test_conflict_is_resolved_only_by_follow_up_evidence():
    e = ev(weather=38.0, peers=(50.0, 5.0, 3))
    e["peer_persistence"] = {"observations": [
        {"timestamp": hour(13), "target_deviation_pct": 48.0, "peers_avg_deviation_pct": 4.0, "compared_buildings_count": 3},
        {"timestamp": hour(12), "target_deviation_pct": 47.0, "peers_avg_deviation_pct": 3.0, "compared_buildings_count": 3}]}
    v = validate_evidence(ML, e)
    assert v.conflicts == [] and v.resolved_conflicts == ["weather_extreme_but_peers_isolated"]
    assert v.consistency == "CONSISTENT"
