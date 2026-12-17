"""Reporting tests use a fake LLM; no API key or quota is required."""
from shared.schemas import MLAnomalyOutput, ReportingDraft
from agentic_system import reporting
from agentic_system.analysis import analyze_evidence, build_peer_benchmark
from agentic_system.investigation import build_steps, collect_evidence

ML = MLAnomalyOutput(
    building_id="Rat_education_Denise", site_id="Rat", sub_primaryspaceusage="College Laboratory",
    sqm=4500.0, timestamp="2017-07-15 02:00:00", actual_kwh=450.0, expected_kwh=280.0,
    excess_kwh=170.0, deviation_percentage=60.7, severity="High",
)


def _inputs(ml=ML, evidence=None):
    ev = evidence if evidence is not None else collect_evidence(ml)
    a = analyze_evidence(ml, ev)
    return ml, build_steps(ml, ev), build_peer_benchmark(ml, a), a


class FakeLLM:
    """Mimics llm.with_structured_output(ReportingDraft).invoke(messages)."""
    def __init__(self, fail_first=False, explanations=None):
        self.fail_first = fail_first
        self.explanations = explanations or ([], [])
        self.calls = 0
        self.last_messages = None

    def with_structured_output(self, schema):
        assert schema is ReportingDraft
        return self

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        if self.fail_first and self.calls == 1:
            raise ValueError("malformed output")
        return ReportingDraft(
            possible_explanations_en=self.explanations[0],
            possible_explanations_ar=self.explanations[1],
        )


def test_exactly_one_llm_call_and_prompt_carries_python_decision_and_allowlist():
    llm = FakeLLM()
    reporting.generate_report(*_inputs(), llm=llm)
    assert llm.calls == 1
    human = llm.last_messages[1][1]
    assert "TRUE_OPERATIONAL_OUTLIER" in human
    assert "allowed_explanations_en" in human and "verified_facts_ar" in human


def test_llm_cannot_change_factual_fields_or_classification():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert r.ml_detection.actual_kwh == 450.0
    assert r.scenario_id == "custom_Rat_education_Denise_2017-07-15 02:00:00"
    assert [s.step_number for s in r.investigation_steps] == [1, 2, 3, 4, 5]
    assert r.peer_benchmark.compared_buildings_count == 2
    assert r.anomaly_type == "TRUE_OPERATIONAL_OUTLIER"


def test_free_form_llm_claim_is_rejected_and_python_allowlist_is_used():
    r = reporting.generate_report(
        *_inputs(),
        llm=FakeLLM(explanations=(["An HVAC override caused the spike."], ["تجاوز نظام التكييف تسبب في الزيادة."])),
    )
    assert "HVAC override" not in " ".join(r.evidence.possible_explanations_en)
    assert r.evidence.possible_explanations_en
    assert len(r.evidence.possible_explanations_en) == len(r.evidence.possible_explanations_ar)


def test_outlier_simulator_uses_python_calculation():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert r.simulator_params.excess_kwh == 170.0
    assert r.simulator_params.potential_energy_savings_kwh == 34.0


def test_seasonal_verdict_has_zero_savings():
    seasonal_ml = ML.model_copy(update={
        "timestamp": "2017-07-20 14:00:00", "actual_kwh": 460.0, "expected_kwh": 445.0,
        "excess_kwh": 15.0, "deviation_percentage": 3.4, "severity": "Low",
    })
    seasonal_ev = {
        "get_building_profile": {"building_id": seasonal_ml.building_id, "site_id": seasonal_ml.site_id,
                                 "sub_primaryspaceusage": seasonal_ml.sub_primaryspaceusage, "sqm": 4500.0},
        "get_meter_history": [{"timestamp": "2017-07-20 13:00:00", "actual_kwh": 455.0}],
        "get_weather_context": {"air_temperature": 38.5},
        "compare_peer_buildings": {"compared_buildings_count": 2, "peers_avg_deviation_pct": 4.1,
                                    "evidence_strength": "MODERATE"},
    }
    r = reporting.generate_report(*_inputs(seasonal_ml, seasonal_ev), llm=FakeLLM())
    assert r.anomaly_type == "SEASONAL_PEAK"
    assert r.simulator_params.excess_kwh == 0
    assert r.simulator_params.potential_cost_savings == 0


def test_retries_when_first_llm_attempt_fails():
    llm = FakeLLM(fail_first=True)
    reporting.generate_report(*_inputs(), llm=llm)
    assert llm.calls == 2


def test_total_llm_failure_uses_python_fallback(monkeypatch):
    class Broken:
        def with_structured_output(self, schema):
            raise RuntimeError("API unavailable")

    r = reporting.generate_report(*_inputs(), llm=Broken())
    assert r.anomaly_type == "TRUE_OPERATIONAL_OUTLIER"
    assert r.executive_summary_en.startswith("TRUE OPERATIONAL OUTLIER:")
    assert r.recommendations
