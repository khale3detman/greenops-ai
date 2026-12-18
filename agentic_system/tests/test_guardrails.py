"""Guardrails against hostile / sloppy LLM output. The LLM here is deliberately adversarial."""
import pytest

from agentic_system import reporting
from agentic_system.analysis import analyze_evidence, build_peer_benchmark
from agentic_system.investigation import build_steps
from agentic_system.reporting import ExplanationDraft, RecommendationDraft, ReportNarrative
from agentic_system.tests.mock_world import history_rows, make_ml, peer_result
from agentic_system.tests.test_reporting import FakeLLM, good_narrative

ML = make_ml()
PROFILE = {"site_id": "S1", "sub_primaryspaceusage": "Laboratory", "sqm": 1000.0}


def build(weather=21.0, peers=(50.0, 5.0, 3), narrative=None):
    ev = {"get_building_profile": PROFILE, "get_meter_history": history_rows(),
          "get_weather_context": {"air_temperature": weather},
          "compare_peer_buildings": peer_result(*peers[:2], count=peers[2])}
    a = analyze_evidence(ML, ev)
    r = reporting.generate_report(ML, build_steps(ML, ev), build_peer_benchmark(ML, a), a,
                                  llm=FakeLLM(narrative or good_narrative()))
    return a, r


def uncertain(narrative):
    return build(weather=None, narrative=narrative)


def rec(en, ar, impact_en="May help.", impact_ar="قد يساعد.", refs=("peers",)):
    return RecommendationDraft(action_en=en, action_ar=ar, expected_impact_en=impact_en,
                               expected_impact_ar=impact_ar, evidence_refs=list(refs))


def test_good_narrative_passes_through_unchanged():
    _, r = build()
    assert "well above what peer buildings show" in r.executive_summary_en
    assert any("equipment schedules" in x.action_en for x in r.recommendations)


def test_uncertain_case_cannot_be_described_as_a_confirmed_anomaly():
    n = good_narrative(summary_en="This is a confirmed operational outlier wasting energy.",
                       summary_ar="هذا هدر تشغيلي مؤكد في الطاقة.")
    a, r = uncertain(n)
    assert a.classification == r.anomaly_type == "UNCERTAIN"
    assert r.executive_summary_en.startswith(reporting.PRELIM_EN)
    assert "outlier" not in r.executive_summary_en.lower() and "wasting" not in r.executive_summary_en.lower()


def test_llm_text_cannot_flip_a_confirmed_class_either():
    n = good_narrative(summary_en="This is simply a seasonal peak and a false alarm.",
                       summary_ar="هذه ذروة موسمية وإنذار كاذب.")
    _, r = build(narrative=n)
    assert r.anomaly_type == "TRUE_OPERATIONAL_OUTLIER"
    assert r.executive_summary_en.startswith("TRUE OPERATIONAL OUTLIER: ")
    assert "false alarm" not in r.executive_summary_en.lower()


def test_unsupported_savings_numbers_are_rejected():
    n = good_narrative(recommendations=[rec("Fix the schedule.", "أصلح الجدول.",
                                            "Will save 500 kWh and 120 dollars.", "سيوفر 500 كيلوواط ساعة.")])
    _, r = build(narrative=n)
    assert all("500" not in x.expected_impact_en for x in r.recommendations)


def test_simulator_backed_numbers_are_allowed_for_a_confirmed_outlier_only():
    n = good_narrative(recommendations=[rec(
        "Review schedules; the scenario estimates up to 10 kWh potential reduction.",
        "راجع الجداول؛ يقدّر السيناريو إمكانية خفض حتى 10 كيلوواط ساعة.", "Potential only.", "محتمل فقط.")])
    _, r = build(narrative=n)
    assert any("10 kWh" in x.action_en for x in r.recommendations)   # simulator: 20% of the 50 kWh excess


def test_interventions_are_rejected_when_the_case_is_uncertain():
    n = good_narrative(recommendations=[rec("Replace the chiller and shut down the HVAC.",
                                            "استبدل المبرد وأوقف التكييف.", refs=("peers",))])
    _, r = uncertain(n)
    assert all("Replace" not in x.action_en for x in r.recommendations)
    assert r.recommendations[0].action_en.startswith("Verify and complete the missing evidence")
    assert r.recommendations[0].priority == 1


def test_overconfident_wording_is_rejected():
    n = good_narrative(possible_explanations=[ExplanationDraft(
        text_en="The HVAC override definitely caused this.", text_ar="تجاوز التكييف هو السبب بالتأكيد.",
        evidence_refs=["peers"])])
    _, r = build(narrative=n)
    assert all("definitely" not in x for x in r.evidence.possible_explanations_en)


def test_bilingual_number_mismatch_is_rejected():
    n = good_narrative(summary_en="Consumption was 450 kWh.", summary_ar="كان الاستهلاك 540 كيلوواط ساعة.")
    _, r = build(narrative=n)
    assert "540" not in r.executive_summary_ar and "450 kWh." not in r.executive_summary_en.split(": ", 1)[1][:20]


def test_arabic_field_containing_english_is_rejected():
    n = good_narrative(summary_ar="The reading is high.")
    _, r = build(narrative=n)
    assert "The reading is high" not in r.executive_summary_ar


def test_hypotheses_are_labelled_with_evidence_or_as_unsupported():
    n = good_narrative(possible_explanations=[
        ExplanationDraft(text_en="A schedule override may be running.", text_ar="قد يكون هناك تجاوز لجدول التشغيل.",
                         evidence_refs=["peers"]),
        ExplanationDraft(text_en="Occupancy may have been higher.", text_ar="قد يكون الإشغال أعلى.", evidence_refs=[])])
    _, r = build(narrative=n)
    en, src = r.evidence.possible_explanations_en, r.evidence.explanation_sources
    assert "based on: peer comparison" in en[0] and src[0] == ["peers"]
    assert "not directly supported" in en[1] and src[1] == []
    assert len(en) == len(r.evidence.possible_explanations_ar) == len(src)


def test_references_to_unavailable_evidence_are_dropped_and_speculation_is_blocked_when_uncertain():
    n = good_narrative(possible_explanations=[ExplanationDraft(
        text_en="High temperature may explain it.", text_ar="قد تفسر درجة الحرارة المرتفعة ذلك.",
        evidence_refs=["weather"])])                              # weather is MISSING in this case
    _, r = uncertain(n)
    assert not any("High temperature" in x for x in r.evidence.possible_explanations_en)
    assert "weather data" in r.evidence.possible_explanations_en[0]   # the caveat comes first


def test_uncertain_report_makes_no_savings_claims_and_keeps_verified_findings():
    a, r = uncertain(good_narrative())
    assert r.simulator_params.excess_kwh == 0 and r.simulator_params.potential_cost_savings == 0
    assert r.evidence.confirmed_findings_en == a.facts_en
    assert r.evidence_quality.can_classify is False and "weather" in r.evidence_quality.missing_evidence


def test_total_nonsense_narrative_still_yields_a_valid_safe_report():
    junk = ReportNarrative(summary_en="", summary_ar="", possible_explanations=[], recommendations=[])
    a, r = build(narrative=junk)
    assert r.anomaly_type == "TRUE_OPERATIONAL_OUTLIER" and r.recommendations


def test_output_validation_node_repairs_a_tampered_response():
    a, r = build()
    tampered = r.model_copy(update={"anomaly_type": "SEASONAL_PEAK"})
    state = {"ml_data": ML, "analysis": a, "final_response": tampered,
             "investigation_steps": r.investigation_steps, "peer_benchmark": r.peer_benchmark}
    out = reporting.output_validation_node(state)
    assert out["final_response"].anomaly_type == "TRUE_OPERATIONAL_OUTLIER"
    assert out["output_checks"]["passed"] is False
    assert any(c.startswith("classification_changed") for c in out["output_checks"]["corrections"])


def test_output_validation_passes_a_clean_response_untouched():
    a, r = build()
    out = reporting.output_validation_node({"ml_data": ML, "analysis": a, "final_response": r,
                                            "investigation_steps": r.investigation_steps,
                                            "peer_benchmark": r.peer_benchmark})
    assert out == {"output_checks": {"passed": True, "corrections": []}}


@pytest.mark.parametrize("weather,peers", [(21.0, (50.0, 5.0, 3)), (38.0, (50.0, 48.0, 3)), (None, (50.0, 5.0, 3))])
def test_fully_deterministic_report_always_passes_output_validation(weather, peers):
    a, r = build(weather, peers)
    from agentic_system.guardrails import validate_response
    fallback = reporting.finalize(None, ML, r.investigation_steps, r.peer_benchmark, a)
    assert validate_response(fallback, a, ML, reporting.build_simulator(ML, a.classification)) == []
