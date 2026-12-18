"""Regression tests for the review findings (confirmed findings source, missing weather)."""
from agentic_system import reporting
from agentic_system.analysis import analyze_evidence, build_peer_benchmark
from agentic_system.investigation import build_steps, collect_evidence
from agentic_system.tests.test_reporting import FakeLLM, ML

PEERS_NOT_ALIGNED = {"compared_buildings_count": 2, "peers_avg_deviation_pct": 1.8, "evidence_strength": "HIGH"}
HISTORY = [{"timestamp": "2017-07-15 01:00:00", "actual_kwh": 285.0}]
PROFILE = {"building_id": "Rat_education_Denise", "site_id": "Rat",
           "sub_primaryspaceusage": "College Laboratory", "sqm": 4500.0}

def _run(ml, ev, llm=None):
    ev = {"get_building_profile": PROFILE, **ev}      # build_steps needs all four tool keys
    a = analyze_evidence(ml, ev)
    r = reporting.generate_report(ml, build_steps(ml, ev), build_peer_benchmark(ml, a), a, llm=llm or FakeLLM())
    return a, r

def test_missing_weather_is_uncertain_not_an_outlier():
    ev = {"get_meter_history": HISTORY, "get_weather_context": {"air_temperature": None},
          "compare_peer_buildings": PEERS_NOT_ALIGNED}
    a = analyze_evidence(ML, ev)
    assert a.verdict_hint == "UNCERTAIN" and "weather" in a.missing_evidence

def test_known_mild_weather_still_gives_outlier():
    ev = {"get_meter_history": HISTORY, "get_weather_context": {"air_temperature": 21.8},
          "compare_peer_buildings": PEERS_NOT_ALIGNED}
    assert analyze_evidence(ML, ev).verdict_hint == "TRUE_OPERATIONAL_OUTLIER"

def test_missing_evidence_is_stated_as_a_confirmed_fact():
    ev = {"get_meter_history": HISTORY, "get_weather_context": {"air_temperature": None},
          "compare_peer_buildings": PEERS_NOT_ALIGNED}
    a = analyze_evidence(ML, ev)
    assert any("No weather record" in f for f in a.facts_en)
    assert len(a.facts_en) == len(a.facts_ar)

def test_confirmed_findings_come_only_from_verified_facts():
    a, r = _run(ML, collect_evidence(ML))
    assert r.evidence.confirmed_findings_en == a.facts_en       # the fake LLM's "a", "b" are discarded
    assert r.evidence.confirmed_findings_ar == a.facts_ar

def test_uncertain_case_is_marked_preliminary_with_a_caveat():
    ev = {"get_meter_history": HISTORY, "get_weather_context": {"air_temperature": None},
          "compare_peer_buildings": PEERS_NOT_ALIGNED}
    a, r = _run(ML, ev)
    assert r.executive_summary_en.startswith("PRELIMINARY ASSESSMENT")
    assert r.executive_summary_ar.startswith("تقييم أولي")
    assert "weather data" in r.evidence.possible_explanations_en[0]
    assert "بيانات الطقس" in r.evidence.possible_explanations_ar[0]
    assert len(r.evidence.possible_explanations_en) == len(r.evidence.possible_explanations_ar)

def test_confident_case_is_not_marked_preliminary():
    a, r = _run(ML, collect_evidence(ML))
    assert a.verdict_hint == "TRUE_OPERATIONAL_OUTLIER"
    assert not r.executive_summary_en.startswith("PRELIMINARY ASSESSMENT")
