"""Deterministic validation of the final bilingual API response."""
from shared.schemas import GreenOpsAnalysisResponse


def validate_final_response(response: GreenOpsAnalysisResponse, approved_verdict: str) -> GreenOpsAnalysisResponse:
    if response.anomaly_type != approved_verdict:
        raise ValueError("Final response classification differs from Python decision")

    bilingual_lists = (
        (response.evidence.confirmed_findings_en, response.evidence.confirmed_findings_ar, "confirmed findings"),
        (response.evidence.possible_explanations_en, response.evidence.possible_explanations_ar, "possible explanations"),
    )
    for en, ar, label in bilingual_lists:
        if len(en) != len(ar):
            raise ValueError(f"{label} are not bilingual-aligned")
        if any(not isinstance(x, str) or not x.strip() for x in en + ar):
            raise ValueError(f"{label} contain an empty item")

    if not response.executive_summary_en.strip() or not response.executive_summary_ar.strip():
        raise ValueError("Executive summary is empty")

    expected_prefixes = {
        "TRUE_OPERATIONAL_OUTLIER": ("TRUE OPERATIONAL OUTLIER:", "انحراف تشغيلي محتمل:"),
        "SEASONAL_PEAK": ("SEASONAL PEAK:", "ذروة موسمية:"),
        "UNCERTAIN": ("PRELIMINARY ASSESSMENT", "تقييم أولي"),
    }
    if approved_verdict not in expected_prefixes:
        raise ValueError(f"Unknown approved classification: {approved_verdict}")
    en_prefix, ar_prefix = expected_prefixes[approved_verdict]
    if not response.executive_summary_en.startswith(en_prefix) or not response.executive_summary_ar.startswith(ar_prefix):
        raise ValueError("Executive summaries conflict with the approved classification")

    if not response.recommendations:
        raise ValueError("At least one deterministic recommendation is required")
    priorities = [item.priority for item in response.recommendations]
    if priorities != sorted(priorities) or len(priorities) != len(set(priorities)):
        raise ValueError("Recommendations must have unique priorities in ascending order")
    for item in response.recommendations:
        for field in (item.action_en, item.action_ar, item.expected_impact_en, item.expected_impact_ar):
            if not isinstance(field, str) or not field.strip():
                raise ValueError("Recommendation fields must be non-empty in both languages")

    simulator = response.simulator_params
    if approved_verdict != "TRUE_OPERATIONAL_OUTLIER":
        if any(value != 0 for value in (
            simulator.excess_kwh,
            simulator.potential_energy_savings_kwh,
            simulator.potential_cost_savings,
            simulator.potential_co2_reduction_kg,
        )):
            raise ValueError("Non-outlier classifications must not claim operational savings")
    return response
