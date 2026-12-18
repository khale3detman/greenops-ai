"""Parity tests verifying the deterministic backend fallback matches the agent pipeline."""
import pytest
from fastapi.testclient import TestClient

from agentic_system import config, workflow
from agentic_system.tests.mock_world import TS, MockWorld, hour, make_ml
from agentic_system.tests.test_reporting import FakeLLM
from backend import main


class BrokenLLM(FakeLLM):
    def invoke(self, messages):
        self.calls += 1
        raise RuntimeError("LLM offline")


@pytest.fixture(autouse=True)
def _clear_cache(monkeypatch):
    monkeypatch.setattr(main, "ANALYSIS_CACHE", {})


def _assert_explainability_complete(resp):
    assert resp.decision_rule is not None
    assert resp.evidence_quality is not None
    assert len(resp.evidence.explanation_sources) == len(resp.evidence.possible_explanations_en)
    assert len(resp.evidence.explanation_sources) == len(resp.evidence.possible_explanations_ar)


def _assert_parity(agent_resp, fb_resp, *, expected_internal_class: str, zero_savings: bool):
    assert agent_resp.anomaly_type == expected_internal_class
    assert fb_resp.decision_rule == agent_resp.decision_rule
    assert fb_resp.evidence_quality == agent_resp.evidence_quality
    assert fb_resp.peer_benchmark == agent_resp.peer_benchmark
    assert fb_resp.evidence.confirmed_findings_en == agent_resp.evidence.confirmed_findings_en
    assert fb_resp.evidence.confirmed_findings_ar == agent_resp.evidence.confirmed_findings_ar
    assert fb_resp.simulator_params == agent_resp.simulator_params
    _assert_explainability_complete(agent_resp)
    _assert_explainability_complete(fb_resp)

    if expected_internal_class == "UNCERTAIN":
        assert fb_resp.assessment_status == "PRELIMINARY"
        assert fb_resp.anomaly_type is None
        assert fb_resp.executive_summary_en.startswith("PRELIMINARY ASSESSMENT")
    else:
        assert fb_resp.assessment_status == "CONFIRMED"
        assert fb_resp.anomaly_type == expected_internal_class

    if zero_savings:
        assert fb_resp.simulator_params.potential_energy_savings_kwh == 0.0
        assert fb_resp.simulator_params.potential_cost_savings == 0.0
        assert fb_resp.simulator_params.potential_co2_reduction_kg == 0.0
    else:
        assert fb_resp.simulator_params.potential_energy_savings_kwh > 0.0
        assert fb_resp.simulator_params.potential_cost_savings > 0.0


@pytest.mark.parametrize(
    "case_name,weather,peers,ml_overrides,history,expected_class,expected_rule,zero_savings",
    [
        (
            "single_peer_isolated_is_uncertain",
            {TS: 21.0},
            {TS: (50.0, 5.0, 1)},
            {},
            None,
            "UNCERTAIN",
            "UNCERTAIN_INSUFFICIENT_EVIDENCE",
            True,
        ),
        (
            "two_peers_low_strength_marginal_is_uncertain",
            {TS: 21.0},
            {TS: (50.0, 36.0, 2)},
            {},
            None,
            "UNCERTAIN",
            "UNCERTAIN_INCONCLUSIVE_EVIDENCE",
            True,
        ),
        (
            "two_peers_low_strength_aligned_extreme_weather_is_seasonal",
            {TS: 38.0},
            {TS: (50.0, 45.0, 2)},
            {},
            None,
            "SEASONAL_PEAK",
            "SEASONAL_WEATHER_AND_PEERS_ALIGNED",
            True,
        ),
        (
            "missing_weather_is_uncertain",
            {TS: None},
            {TS: (50.0, 5.0, 3)},
            {},
            None,
            "UNCERTAIN",
            "UNCERTAIN_INSUFFICIENT_EVIDENCE",
            True,
        ),
        (
            "mild_weather_aligned_peers_minor_deviation_is_uncertain",
            {TS: 21.0},
            {TS: (10.0, 8.0, 3)},
            {"actual_kwh": 110.0, "expected_kwh": 100.0, "excess_kwh": 10.0, "deviation_percentage": 10.0, "severity": "Low"},
            [
                {"timestamp": hour(h), "actual_kwh": 100.0, "expected_kwh": 100.0, "excess_kwh": 0.0}
                for h in range(2, 14)
            ]
            + [{"timestamp": TS, "actual_kwh": 110.0, "expected_kwh": 100.0, "excess_kwh": 10.0}],
            "UNCERTAIN",
            "UNCERTAIN_CONFLICTING_EVIDENCE",
            True,
        ),
        (
            "mild_weather_reliable_isolated_peers_is_outlier",
            {TS: 21.0},
            {TS: (50.0, 5.0, 3)},
            {},
            None,
            "TRUE_OPERATIONAL_OUTLIER",
            "OUTLIER_ISOLATED_UNDER_NORMAL_WEATHER",
            False,
        ),
    ],
)
def test_agent_and_fallback_produce_identical_decisions(
    monkeypatch,
    case_name,
    weather,
    peers,
    ml_overrides,
    history,
    expected_class,
    expected_rule,
    zero_savings,
):
    ml = make_ml(**ml_overrides)
    MockWorld(monkeypatch, weather=weather, peers=peers, history=history)
    monkeypatch.setattr(config, "get_llm", lambda: FakeLLM())

    agent_resp = workflow.run_greenops_pipeline(ml)
    fb_resp = main._build_dynamic_fallback_analysis(ml)

    assert agent_resp.decision_rule == expected_rule, case_name
    _assert_parity(agent_resp, fb_resp, expected_internal_class=expected_class, zero_savings=zero_savings)


def test_analyze_endpoint_fallback_matches_agent_on_single_peer_and_populates_fields(monkeypatch):
    ml = make_ml()
    MockWorld(monkeypatch, weather={TS: 21.0}, peers={TS: (50.0, 5.0, 1)})

    monkeypatch.setattr(config, "get_llm", lambda: FakeLLM())
    agent_resp = workflow.run_greenops_pipeline(ml)

    broken = BrokenLLM()
    monkeypatch.setattr(config, "get_llm", lambda: broken)
    res = TestClient(main.app).post("/analyze", json={"ml_data": ml.model_dump(), "use_cache": False})
    assert res.status_code == 200
    assert broken.calls == config.LLM_MAX_ATTEMPTS

    body = res.json()
    assert body["assessment_status"] == "PRELIMINARY"
    assert body["anomaly_type"] is None
    assert body["decision_rule"] == agent_resp.decision_rule == "UNCERTAIN_INSUFFICIENT_EVIDENCE"
    assert body["evidence_quality"] == agent_resp.evidence_quality.model_dump()
    assert body["evidence_quality"]["can_classify"] is False
    assert len(body["evidence"]["explanation_sources"]) == len(body["evidence"]["possible_explanations_en"])
    assert len(body["evidence"]["explanation_sources"]) == len(body["evidence"]["possible_explanations_ar"])
    assert body["simulator_params"]["potential_cost_savings"] == 0.0
    assert body["simulator_params"]["potential_energy_savings_kwh"] == 0.0


@pytest.mark.parametrize(
    "scenario_id,expected_status,expected_type,zero_savings",
    [
        ("scenario_01", "CONFIRMED", "TRUE_OPERATIONAL_OUTLIER", False),
        ("scenario_02", "CONFIRMED", "SEASONAL_PEAK", True),
        ("scenario_03", "CONFIRMED", "TRUE_OPERATIONAL_OUTLIER", False),
        ("scenario_04", "PRELIMINARY", None, True),
    ],
)
def test_precomputed_scenarios_match_deterministic_pipeline(scenario_id, expected_status, expected_type, zero_savings):
    from backend.scenarios_data import PRECOMPUTED_RESPONSES

    cur = PRECOMPUTED_RESPONSES[scenario_id]
    det = main._build_dynamic_fallback_analysis(cur.ml_detection)

    assert cur.assessment_status == expected_status
    assert cur.anomaly_type == expected_type
    assert cur.assessment_status == det.assessment_status
    assert cur.anomaly_type == det.anomaly_type
    assert cur.decision_rule == det.decision_rule
    assert cur.evidence_quality == det.evidence_quality
    assert cur.peer_benchmark == det.peer_benchmark
    assert cur.evidence.confirmed_findings_en == det.evidence.confirmed_findings_en
    assert cur.evidence.confirmed_findings_ar == det.evidence.confirmed_findings_ar
    assert cur.simulator_params == det.simulator_params
    _assert_explainability_complete(cur)

    if zero_savings:
        assert cur.simulator_params.excess_kwh == 0.0
        assert cur.simulator_params.potential_energy_savings_kwh == 0.0
        assert cur.simulator_params.potential_cost_savings == 0.0
        assert cur.simulator_params.potential_co2_reduction_kg == 0.0
    else:
        assert cur.simulator_params.potential_energy_savings_kwh > 0.0
        assert cur.simulator_params.potential_cost_savings > 0.0
