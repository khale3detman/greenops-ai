"""The Python decision engine: every rule, and the guarantee that weak evidence never becomes a class."""
import pytest

from agentic_system.analysis import analyze_evidence
from agentic_system.tests.mock_world import hour, history_rows, make_ml, peer_result

ML = make_ml()
PROFILE = {"site_id": "S1"}


def run(weather=21.0, peers=(50.0, 5.0, 3), extra=None, ml=ML, history=None):
    ev = {
        "get_building_profile": PROFILE,
        "get_meter_history": history_rows() if history is None else history,
        "get_weather_context": {"air_temperature": weather},
        "compare_peer_buildings": peer_result(*peers[:2], count=peers[2]),
        **(extra or {}),
    }
    return analyze_evidence(ml, ev)


@pytest.mark.parametrize("weather,peers,expected,rule", [
    (21.0, (50.0, 5.0, 3), "TRUE_OPERATIONAL_OUTLIER", "OUTLIER_ISOLATED_UNDER_NORMAL_WEATHER"),
    (38.0, (50.0, 48.0, 3), "SEASONAL_PEAK", "SEASONAL_WEATHER_AND_PEERS_ALIGNED"),
    (38.0, (50.0, 5.0, 3), "UNCERTAIN", "UNCERTAIN_CONFLICTING_EVIDENCE"),      # not yet investigated
    (21.0, (50.0, 48.0, 3), "UNCERTAIN", "UNCERTAIN_CONFLICTING_EVIDENCE"),
    (21.0, (50.0, 80.0, 3), "UNCERTAIN", "UNCERTAIN_CONFLICTING_EVIDENCE"),      # peers deviate MORE than target
    (None, (50.0, 5.0, 3), "UNCERTAIN", "UNCERTAIN_INSUFFICIENT_EVIDENCE"),
    (21.0, (50.0, 5.0, 1), "UNCERTAIN", "UNCERTAIN_INSUFFICIENT_EVIDENCE"),
])
def test_rule_table(weather, peers, expected, rule):
    a = run(weather, peers)
    assert a.classification == expected and a.decision.rule_id == rule
    assert a.verdict_hint == expected                      # legacy alias stays in sync
    assert len(a.decision.reasons_en) == len(a.decision.reasons_ar) >= 1


def test_marginal_peer_gap_is_not_enough_for_an_outlier():
    # gap between the tolerance (12) and the tool's MODERATE strength (15): inconclusive, not a verdict
    ml = make_ml(deviation_percentage=50.0)
    a = run(21.0, (50.0, 37.0, 3), ml=ml)
    assert a.validation.signals.peer_signal == "MARGINAL"
    assert a.classification == "UNCERTAIN" and a.decision.rule_id == "UNCERTAIN_INCONCLUSIVE_EVIDENCE"


def test_minor_deviation_under_extreme_weather_is_seasonal():
    ml = make_ml(actual_kwh=110.0, expected_kwh=100.0, excess_kwh=10.0, deviation_percentage=10.0)
    a = run(38.0, (10.0, 0.0, 3), ml=ml)
    # gap 10 <= tolerance: aligned. Also try the marginal route with a 14% deviation:
    assert a.classification == "SEASONAL_PEAK"
    ml14 = make_ml(actual_kwh=114.0, expected_kwh=100.0, excess_kwh=14.0, deviation_percentage=14.0)
    a14 = run(38.0, (14.0, 0.0, 3), ml=ml14)
    assert a14.classification == "SEASONAL_PEAK"
    assert a14.decision.rule_id == "SEASONAL_MINOR_DEVIATION_UNDER_EXTREME_WEATHER"


def test_persistent_isolated_excess_under_shared_extreme_weather_is_an_outlier():
    obs = [{"timestamp": hour(h), "target_deviation_pct": 45.0, "peers_avg_deviation_pct": 4.0,
            "compared_buildings_count": 3} for h in (13, 12)]
    a = run(38.0, extra={"peer_persistence": {"observations": obs}})
    assert a.classification == "TRUE_OPERATIONAL_OUTLIER"
    assert a.decision.rule_id == "OUTLIER_PERSISTENT_ISOLATED_UNDER_SHARED_WEATHER"


def test_non_persistent_gap_stays_uncertain():
    obs = [{"timestamp": hour(13), "target_deviation_pct": 45.0, "peers_avg_deviation_pct": 4.0, "compared_buildings_count": 3},
           {"timestamp": hour(12), "target_deviation_pct": 6.0, "peers_avg_deviation_pct": 4.0, "compared_buildings_count": 3}]
    a = run(38.0, extra={"peer_persistence": {"observations": obs}})
    assert a.classification == "UNCERTAIN"


def test_peers_aligned_after_sustained_weather_is_seasonal():
    obs = [{"timestamp": hour(13), "air_temperature": 36.0}, {"timestamp": hour(12), "air_temperature": 37.0}]
    a = run(21.0, (50.0, 48.0, 3), extra={"weather_lookback": {"observations": obs}})
    assert a.classification == "SEASONAL_PEAK"
    assert a.decision.rule_id == "SEASONAL_PEERS_ALIGNED_AFTER_SUSTAINED_WEATHER"


def test_inconclusive_follow_up_does_not_decide():
    obs = [{"timestamp": hour(13), "air_temperature": 36.0}]          # one observation only
    a = run(21.0, (50.0, 48.0, 3), extra={"weather_lookback": {"observations": obs}})
    assert a.classification == "UNCERTAIN"


def test_insufficient_evidence_can_never_become_a_definite_class():
    """Property check over a grid of degraded evidence: no data gap may yield a confirmed class."""
    for weather in (None, 21.0, 38.0, 500.0):
        for peers in ((50.0, 5.0, 0), (50.0, 5.0, 1), (50.0, 5.0, 3)):
            for hist in ([], None):
                a = run(weather, peers, history=hist)
                v = a.validation
                if not v.can_classify:
                    assert a.classification == "UNCERTAIN", (weather, peers, hist)
