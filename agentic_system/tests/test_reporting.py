"""The LLM is faked, so no API key and no quota are used."""
import pytest

from shared.schemas import (
    ActionRecommendation, EvidenceReport, GreenOpsAnalysisResponse,
    ImpactSimulatorParams, MLAnomalyOutput, PeerBenchmarkResult,
)

from agentic_system import reporting
from agentic_system.analysis import analyze_evidence, build_peer_benchmark
from agentic_system.investigation import build_steps, collect_evidence

ML = MLAnomalyOutput(
    building_id="Rat_education_Denise", site_id="Rat", sub_primaryspaceusage="College Laboratory",
    sqm=4500.0, timestamp="2017-07-15 02:00:00", actual_kwh=450.0, expected_kwh=280.0,
    excess_kwh=170.0, deviation_percentage=60.7, severity="High",
)


def _inputs():
    ev = collect_evidence(ML)
    a = analyze_evidence(ML, ev)
    return ML, build_steps(ML, ev), build_peer_benchmark(ML, a), a


class FakeLLM:
    """Mimics llm.with_structured_output(schema).invoke(messages)."""
    def __init__(self, anomaly_type="TRUE_OPERATIONAL_OUTLIER", fail_first=False):
        self.anomaly_type, self.fail_first = anomaly_type, fail_first
        self.calls, self.last_messages = 0, None

    def with_structured_output(self, schema):
        assert schema is GreenOpsAnalysisResponse
        return self

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        if self.fail_first and self.calls == 1:
            raise ValueError("malformed output")
        return GreenOpsAnalysisResponse(
            scenario_id="llm_made_up", anomaly_type=self.anomaly_type,
            ml_detection=ML.model_copy(update={"actual_kwh": 1.0}),        # LLM tries to change a fact
            investigation_steps=[],
            peer_benchmark=PeerBenchmarkResult(
                site_id="x", building_type="x", compared_buildings_count=9, target_deviation_pct=0,
                peers_avg_deviation_pct=0, evidence_strength="HIGH", summary_en="", summary_ar=""),
            evidence=EvidenceReport(
                confirmed_findings_en=["a", "b"], confirmed_findings_ar=["أ"],   # misaligned on purpose
                possible_explanations_en=["may be an HVAC override"],
                possible_explanations_ar=["قد يكون تجاوزاً في جدول التكييف"]),
            executive_summary_en="TRUE OPERATIONAL OUTLIER: ...", executive_summary_ar="هدر تشغيلي شاذ: ...",
            recommendations=[
                ActionRecommendation(priority=2, action_en="b", action_ar="ب",
                                     expected_impact_en="b", expected_impact_ar="ب"),
                ActionRecommendation(priority=1, action_en="a", action_ar="أ",
                                     expected_impact_en="a", expected_impact_ar="أ")],
            simulator_params=ImpactSimulatorParams(
                excess_kwh=0, potential_energy_savings_kwh=0, potential_cost_savings=0,
                potential_co2_reduction_kg=0))


def test_exactly_one_llm_call_and_prompt_carries_facts_and_hint():
    llm = FakeLLM()
    reporting.generate_report(*_inputs(), llm=llm)
    assert llm.calls == 1
    human = llm.last_messages[1][1]
    assert "TRUE_OPERATIONAL_OUTLIER" in human           # the verdict hint
    assert "verified_facts_ar" in human and "Saturday" in human


def test_llm_cannot_change_factual_fields():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert r.ml_detection.actual_kwh == 450.0
    assert r.scenario_id == "custom_Rat_education_Denise_2017-07-15 02:00:00"
    assert [s.step_number for s in r.investigation_steps] == [1, 2, 3, 4, 5]
    assert r.peer_benchmark.compared_buildings_count == 2
    assert r.from_cache is False


def test_evidence_lists_are_aligned_and_recommendations_sorted():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert len(r.evidence.confirmed_findings_ar)>0
    assert len(r.evidence.confirmed_findings_en)==len(r.evidence.confirmed_findings_ar)
    assert len(r.evidence.possible_explanations_en) == len(r.evidence.possible_explanations_ar) == 1
    assert [x.priority for x in r.recommendations] == [1, 2]


def test_outlier_simulator_uses_real_excess():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert r.simulator_params.excess_kwh == 170.0
    assert r.simulator_params.potential_energy_savings_kwh == 34.0     # 20% of 170


def test_seasonal_peak_has_zero_savings():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM(anomaly_type="SEASONAL_PEAK"))
    assert r.anomaly_type == "SEASONAL_PEAK"
    assert r.simulator_params.potential_cost_savings == 0.0


def test_retries_once_when_output_is_malformed():
    llm = FakeLLM(fail_first=True)
    reporting.generate_report(*_inputs(), llm=llm)
    assert llm.calls == 2


def test_total_failure_raises_so_backend_fallback_can_take_over():
    class Broken(FakeLLM):
        def invoke(self, messages):
            raise RuntimeError("API down")
    with pytest.raises(RuntimeError):
        reporting.generate_report(*_inputs(), llm=Broken())