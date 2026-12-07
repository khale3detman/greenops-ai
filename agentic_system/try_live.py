"""Manual check with the REAL Gemini model (uses your free quota: one call)."""
import os
import sys

from shared.schemas import MLAnomalyOutput

from agentic_system.analysis import analyze_evidence, build_peer_benchmark
from agentic_system.investigation import build_steps, collect_evidence
from agentic_system.reporting import generate_report

SCENARIO_01 = MLAnomalyOutput(
    building_id="Rat_education_Denise", site_id="Rat", sub_primaryspaceusage="College Laboratory",
    sqm=4500.0, timestamp="2017-07-15 02:00:00", actual_kwh=450.0, expected_kwh=280.0,
    excess_kwh=170.0, deviation_percentage=60.7, severity="High",
)


def main(llm=None):
    sys.stdout.reconfigure(encoding="utf-8")
    if llm is None and not os.getenv("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY is not set in this terminal.")
    ml = SCENARIO_01
    evidence = collect_evidence(ml)
    steps = build_steps(ml, evidence)
    analysis = analyze_evidence(ml, evidence)
    peer = build_peer_benchmark(ml, analysis)
    r = generate_report(ml, steps, peer, analysis, llm=llm)

    print("hint            :", analysis.verdict_hint)
    print("anomaly_type    :", r.anomaly_type)
    print("\n[EN summary]", r.executive_summary_en)
    print("[AR summary]", r.executive_summary_ar)
    print("\nCONFIRMED (AR):")
    for x in r.evidence.confirmed_findings_ar:
        print(" -", x)
    print("\nPOSSIBLE (AR):")
    for x in r.evidence.possible_explanations_ar:
        print(" -", x)
    print("\nRECOMMENDATIONS:")
    for x in r.recommendations:
        print(f" {x.priority}. {x.action_en}\n    {x.action_ar}")
    print("\nsimulator:", r.simulator_params.potential_energy_savings_kwh, "kWh |",
          r.simulator_params.potential_cost_savings, "cost |",
          r.simulator_params.potential_co2_reduction_kg, "kg CO2")


if __name__ == "__main__":
    main()