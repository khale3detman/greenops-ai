"""Adaptive investigation through the real LangGraph workflow, with scripted synthetic tools."""
import pytest

from agentic_system import config
from agentic_system.tests.mock_world import MockWorld, TS, hour, history_rows, make_ml
from agentic_system.tests.test_reporting import FakeLLM
from agentic_system.workflow import build_greenops_graph

ML = make_ml()


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(config, "get_llm", lambda: fake)
    return fake


def run(llm_unused=None):
    return build_greenops_graph().invoke({"ml_data": ML})


def test_sufficient_evidence_triggers_no_extra_investigation(monkeypatch, llm):
    w = MockWorld(monkeypatch)                                   # mild weather, isolated peers
    out = run()
    assert out["final_response"].anomaly_type == "TRUE_OPERATIONAL_OUTLIER"
    assert out["investigation_round"] == 0 and out["investigation_log"] == []
    assert out["stop_reason"] == "evidence_sufficient"
    assert all(n == 1 for n in w.calls.values())                 # every tool exactly once
    assert len(out["investigation_steps"]) == 5 and llm.calls == 1


def test_transient_tool_failure_is_retried_once_and_recovers(monkeypatch, llm):
    w = MockWorld(monkeypatch, fail={"get_weather_context": 1})
    out = run()
    assert w.calls["get_weather_context"] == 2
    assert out["final_response"].anomaly_type == "TRUE_OPERATIONAL_OUTLIER"
    steps = out["investigation_steps"]
    assert steps[-1].step_name == "Follow-up: Tool Retried" and "recovered" in steps[-1].summary_en
    assert "No weather record" not in steps[3].summary_en        # base step rebuilt, not stale
    assert llm.calls == 1


def test_persistent_failure_stops_after_the_retry_limit(monkeypatch, llm):
    w = MockWorld(monkeypatch, fail={"get_weather_context": 99})
    out = run()
    assert w.calls["get_weather_context"] == 1 + config.TOOL_RETRY_LIMIT
    r = out["final_response"]
    assert r.anomaly_type == "UNCERTAIN" and r.executive_summary_en.startswith("PRELIMINARY ASSESSMENT")
    assert out["stop_reason"] == "no_further_investigation_possible"
    assert r.evidence_quality.reliability == "LOW"


def test_missing_weather_record_has_no_alternative_tool_so_nothing_is_retried(monkeypatch, llm):
    w = MockWorld(monkeypatch, weather={})                       # tool works, record absent
    out = run()
    assert w.calls["get_weather_context"] == 1 and out["investigation_log"] == []
    assert out["final_response"].anomaly_type == "UNCERTAIN"


def test_conflict_extreme_weather_vs_isolated_peers_checks_persistence(monkeypatch, llm):
    peers = {TS: (50.0, 5.0, 3), hour(13): (48.0, 4.0, 3), hour(12): (47.0, 3.0, 3)}
    w = MockWorld(monkeypatch, weather={TS: 38.0}, peers=peers)
    out = run()
    assert w.calls["compare_peer_buildings"] == 3                # anomaly time + 2 earlier observations
    asked = [kw["timestamp"] if kw else a[1] for a, kw in w.args["compare_peer_buildings"]]
    assert set(asked) == {TS, hour(13), hour(12)}
    r = out["final_response"]
    assert r.anomaly_type == "TRUE_OPERATIONAL_OUTLIER"
    assert r.decision_rule == "OUTLIER_PERSISTENT_ISOLATED_UNDER_SHARED_WEATHER"
    assert out["investigation_steps"][-1].step_name == "Follow-up: Peer Gap Persistence"
    assert llm.calls == 1


def test_conflict_not_resolved_by_follow_up_stays_uncertain(monkeypatch, llm):
    peers = {TS: (50.0, 5.0, 3), hour(13): (6.0, 5.0, 3), hour(12): (5.0, 4.0, 3)}
    MockWorld(monkeypatch, weather={TS: 38.0}, peers=peers)
    out = run()
    r = out["final_response"]
    assert r.anomaly_type == "UNCERTAIN" and r.evidence_quality.consistency == "CONFLICTING"
    assert out["investigation_round"] == 1                       # tried once, did not loop


def test_conflict_mild_weather_vs_aligned_peers_checks_weather_lookback(monkeypatch, llm):
    peers = {TS: (50.0, 48.0, 3)}
    w = MockWorld(monkeypatch, weather={TS: 21.0, hour(13): 36.0, hour(12): 37.0}, peers=peers)
    out = run()
    assert w.calls["get_weather_context"] == 3
    assert out["final_response"].anomaly_type == "SEASONAL_PEAK"
    assert out["final_response"].decision_rule == "SEASONAL_PEERS_ALIGNED_AFTER_SUSTAINED_WEATHER"


def test_conflict_without_earlier_observations_is_not_investigated(monkeypatch, llm):
    w = MockWorld(monkeypatch, weather={TS: 38.0}, history=[{"timestamp": TS, "actual_kwh": 150.0,
                                                            "expected_kwh": 100.0, "excess_kwh": 50.0}])
    out = run()
    assert w.calls["compare_peer_buildings"] == 1 and out["investigation_log"] == []
    assert out["final_response"].anomaly_type == "UNCERTAIN"


def test_truncated_unusable_history_is_re_queried_with_a_larger_window(monkeypatch, llm):
    bad = [{"timestamp": hour(h), "actual_kwh": None, "expected_kwh": 100.0} for h in range(13, 1, -1)]
    old = [{"timestamp": f"2020-06-{d:02d} 10:00:00", "actual_kwh": 100.0, "expected_kwh": 100.0}
           for d in range(1, 21)]
    w = MockWorld(monkeypatch, history=old + sorted(bad, key=lambda r: r["timestamp"]) +
                  [{"timestamp": TS, "actual_kwh": 150.0, "expected_kwh": 100.0}])
    out = run()
    assert w.calls["get_meter_history"] == 2
    limits = [a[2] for a, _ in w.args["get_meter_history"]]      # tool wrapper passes limit positionally
    assert limits == [config.HISTORY_DEFAULT_LIMIT, config.HISTORY_EXPANDED_LIMIT]
    assert out["investigation_log"][0]["action"] == "expand_meter_history"
    assert "meter_history" not in out["validation"].missing_evidence


def test_round_limit_is_a_hard_stop(monkeypatch, llm):
    # Round 1 recovers weather (retry) which reveals a conflict; round 2 would check persistence.
    monkeypatch.setattr(config, "MAX_INVESTIGATION_ROUNDS", 1)
    peers = {TS: (50.0, 5.0, 3), hour(13): (48.0, 4.0, 3), hour(12): (47.0, 3.0, 3)}
    w = MockWorld(monkeypatch, weather={TS: 38.0}, peers=peers, fail={"get_weather_context": 1})
    out = run()
    assert out["investigation_round"] == 1 and out["stop_reason"] == "max_rounds_reached"
    assert w.calls["compare_peer_buildings"] == 1                # persistence check never ran
    assert out["final_response"].anomaly_type == "UNCERTAIN"


def test_two_rounds_can_chain_when_the_limit_allows(monkeypatch, llm):
    peers = {TS: (50.0, 5.0, 3), hour(13): (48.0, 4.0, 3), hour(12): (47.0, 3.0, 3)}
    MockWorld(monkeypatch, weather={TS: 38.0}, peers=peers, fail={"get_weather_context": 1})
    out = run()
    assert out["investigation_round"] == 2
    assert [e["action"] for e in out["investigation_log"]] == ["retry:get_weather_context", "peer_persistence"]
    assert out["final_response"].anomaly_type == "TRUE_OPERATIONAL_OUTLIER"


def test_follow_up_steps_are_bilingual_and_numbered_after_the_base_steps(monkeypatch, llm):
    MockWorld(monkeypatch, fail={"get_weather_context": 1})
    steps = run()["investigation_steps"]
    assert [s.step_number for s in steps] == list(range(1, len(steps) + 1))
    assert all(s.summary_en.strip() and s.summary_ar.strip() for s in steps)
    assert "?" not in "".join(s.summary_ar for s in steps)       # no corrupted Arabic placeholders
