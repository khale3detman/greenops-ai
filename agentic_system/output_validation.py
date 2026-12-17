"""Deterministic validation and safe fallback for the final API response."""
from shared.schemas import GreenOpsAnalysisResponse

def validate_final_response(response: GreenOpsAnalysisResponse, approved_verdict: str) -> GreenOpsAnalysisResponse:
    if response.anomaly_type != approved_verdict:
        raise ValueError("Final response classification differs from Python decision")
    if len(response.evidence.confirmed_findings_en) != len(response.evidence.confirmed_findings_ar):
        raise ValueError("Confirmed findings are not bilingual-aligned")
    if len(response.evidence.possible_explanations_en) != len(response.evidence.possible_explanations_ar):
        raise ValueError("Possible explanations are not bilingual-aligned")
    if not response.executive_summary_en.strip() or not response.executive_summary_ar.strip():
        raise ValueError("Executive summary is empty")
    expected_prefix = {
        "TRUE_OPERATIONAL_OUTLIER": "TRUE OPERATIONAL OUTLIER:",
        "SEASONAL_PEAK": "SEASONAL PEAK:",
        "UNCERTAIN": "PRELIMINARY ASSESSMENT",
    }[approved_verdict]
    if not response.executive_summary_en.startswith(expected_prefix):
        raise ValueError("Executive summary conflicts with the approved classification")
    if approved_verdict == "UNCERTAIN":
        if not response.executive_summary_en.startswith("PRELIMINARY ASSESSMENT"):
            raise ValueError("UNCERTAIN report must be marked preliminary")
        if response.simulator_params.excess_kwh != 0:
            raise ValueError("UNCERTAIN case cannot claim operationally recoverable excess")
    return response
