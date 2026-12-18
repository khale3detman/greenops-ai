"""The LLM is faked, so no API key and no quota are used."""
import pytest
from shared.schemas import MLAnomalyOutput
from agentic_system import reporting
from agentic_system.analysis import analyze_evidence, build_peer_benchmark
from agentic_system.investigation import build_steps, collect_evidence
from agentic_system.reporting import ExplanationDraft, RecommendationDraft, ReportNarrative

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
    def __init__(self, narrative=None, fail_first=False):
        self.narrative = narrative or good_narrative()
        self.fail_first = fail_first
        self.calls, self.last_messages = 0, None

    def with_structured_output(self, schema):
        assert schema is ReportNarrative     # the LLM is never asked for a classification
        return self

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        if self.fail_first and self.calls == 1:
            raise ValueError("malformed output")
        return self.narrative


def good_narrative(**overrides) -> ReportNarrative:
    data = dict(
        summary_en="The reading is well above what peer buildings show under mild weather.",
        summary_ar="القراءة أعلى بكثير مما تظهره المباني المثيلة في ظل طقس معتدل.",
        possible_explanations=[ExplanationDraft(
            text_en="An equipment schedule override may have kept loads running.",
            text_ar="قد يكون تجاوز جدول تشغيل المعدات أبقى الأحمال تعمل.",
            evidence_refs=["peers", "weather"])],
        recommendations=[RecommendationDraft(
            action_en="Review overnight equipment schedules for this laboratory.",
            action_ar="راجع جداول تشغيل المعدات الليلية لهذا المختبر.",
            expected_impact_en="May reveal equipment running when it is not needed.",
            expected_impact_ar="قد يكشف عن معدات تعمل دون حاجة.",
            evidence_refs=["peers"])],
    )
    data.update(overrides)
    return ReportNarrative(**data)


def test_exactly_one_llm_call_and_prompt_carries_facts_and_final_classification():
    llm = FakeLLM()
    reporting.generate_report(*_inputs(), llm=llm)
    assert llm.calls == 1
    human = llm.last_messages[1][1]
    assert '"final_classification": "TRUE_OPERATIONAL_OUTLIER"' in human
    assert '"classification_is_final": true' in human
    assert "verified_facts_ar" in human and "Saturday" in human


def test_llm_cannot_change_factual_fields():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert r.ml_detection.actual_kwh == 450.0
    assert r.scenario_id == "custom_Rat_education_Denise_2017-07-15 02:00:00"
    assert [s.step_number for s in r.investigation_steps] == [1, 2, 3, 4, 5]
    assert r.peer_benchmark.compared_buildings_count == 2
    assert r.from_cache is False


def test_evidence_lists_are_aligned_and_recommendations_numbered():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert len(r.evidence.confirmed_findings_ar) > 0
    assert len(r.evidence.confirmed_findings_en) == len(r.evidence.confirmed_findings_ar)
    assert len(r.evidence.possible_explanations_en) == len(r.evidence.possible_explanations_ar) == 1
    assert len(r.evidence.explanation_sources) == 1
    assert [x.priority for x in r.recommendations] == [1, 2]


def test_outlier_simulator_uses_real_excess():
    r = reporting.generate_report(*_inputs(), llm=FakeLLM())
    assert r.simulator_params.excess_kwh == 170.0
    assert r.simulator_params.potential_energy_savings_kwh == 34.0     # 20% of 170


def test_seasonal_peak_has_zero_savings():
    from agentic_system.tests.test_analysis import SEASONAL_ML, SEASONAL_EVIDENCE
    a = analyze_evidence(SEASONAL_ML, SEASONAL_EVIDENCE)
    ev = {"get_building_profile": {"site_id": "Rat"}, **SEASONAL_EVIDENCE}
    r = reporting.generate_report(SEASONAL_ML, build_steps(SEASONAL_ML, ev), build_peer_benchmark(SEASONAL_ML, a), a,
                                  llm=FakeLLM(good_narrative(
                                      summary_en="Consumption moved together with peer buildings during a heatwave.",
                                      summary_ar="تحرك الاستهلاك مع المباني المثيلة خلال موجة حر.",
                                      possible_explanations=[], recommendations=[])))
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
