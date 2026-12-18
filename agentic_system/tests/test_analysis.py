from shared.schemas import MLAnomalyOutput
from agentic_system.analysis import analysis_node, analyze_evidence, build_peer_benchmark
from agentic_system.investigation import collect_evidence

ML = MLAnomalyOutput(
    building_id="Rat_education_Denise", site_id="Rat", sub_primaryspaceusage="College Laboratory",
    sqm=4500.0, timestamp="2017-07-15 02:00:00", actual_kwh=450.0, expected_kwh=280.0,
    excess_kwh=170.0, deviation_percentage=60.7, severity="High",
)

# Hand-made evidence shaped like the tool outputs (scenario 04 is not in the database).
SEASONAL_ML = ML.model_copy(update={
    "timestamp": "2017-07-20 14:00:00", "actual_kwh": 460.0, "expected_kwh": 445.0,
    "excess_kwh": 15.0, "deviation_percentage": 3.4, "severity": "Low"})
SEASONAL_EVIDENCE = {
    "get_meter_history": [{"timestamp": "2017-07-20 13:00:00", "actual_kwh": 455.0}],
    "get_weather_context": {"air_temperature": 38.5},
    "compare_peer_buildings": {"compared_buildings_count": 2, "peers_avg_deviation_pct": 4.1,
                               "evidence_strength": "MODERATE"},
}


def test_real_db_scenario_is_true_outlier():
    a = analyze_evidence(ML, collect_evidence(ML))
    assert a.verdict_hint == "TRUE_OPERATIONAL_OUTLIER"
    assert not a.extreme_weather and not a.peers_aligned
    assert a.peers_count == 2 and a.peer_gap_pct > 12
    assert a.weekday_en == "Saturday" and a.weekday_ar == "السبت"


def test_heatwave_with_aligned_peers_is_seasonal_peak():
    a = analyze_evidence(SEASONAL_ML, SEASONAL_EVIDENCE)
    assert a.extreme_weather and a.peers_aligned
    assert a.verdict_hint == "SEASONAL_PEAK"


def test_missing_evidence_gives_uncertain_not_a_crash():
    ml = ML.model_copy(update={"building_id": "Nope", "timestamp": "2030-01-01 00:00:00"})
    a = analyze_evidence(ml, collect_evidence(ml))
    assert a.verdict_hint == "UNCERTAIN"
    assert {"meter_history", "weather", "peers"} <= set(a.missing_evidence)


def test_facts_are_bilingual_and_aligned():
    a = analyze_evidence(ML, collect_evidence(ML))
    assert a.facts_en and len(a.facts_en) == len(a.facts_ar)
    assert all(f.strip() for f in a.facts_en + a.facts_ar)


def test_peer_benchmark_object_is_valid():
    a = analyze_evidence(ML, collect_evidence(ML))
    peer = build_peer_benchmark(ML, a)
    assert peer.compared_buildings_count == 2
    assert peer.target_deviation_pct == 60.7
    assert peer.summary_en and peer.summary_ar


def test_node_writes_analysis_and_peer_benchmark():
    out = analysis_node({"ml_data": ML, "evidence": collect_evidence(ML)})
    assert set(out) == {"analysis", "validation", "peer_benchmark"}

def test_missing_weather_with_aligned_peers_and_minor_dev_is_uncertain():
    ev = {**SEASONAL_EVIDENCE, "get_weather_context": {}}
    a = analyze_evidence(SEASONAL_ML, ev)
    assert a.peers_aligned and SEASONAL_ML.deviation_percentage < 15.0
    assert a.verdict_hint == "UNCERTAIN"
