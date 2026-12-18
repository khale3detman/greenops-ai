"""Shared state flowing through the LangGraph workflow."""
from typing import Any, Dict, List, Optional, TypedDict
from shared.schemas import GreenOpsAnalysisResponse, InvestigationStep, MLAnomalyOutput

class GreenOpsState(TypedDict, total=False):
    ml_data: MLAnomalyOutput                    # input from the ML model
    evidence: Dict[str, Any]                    # raw tool outputs, keyed by tool / follow-up name
    tool_status: Dict[str, str]                 # tool -> "ok" | "error" | "exception"
    investigation_steps: List[InvestigationStep]
    investigation_log: List[Dict[str, Any]]     # every follow-up action taken (audit trail)
    investigation_round: int                    # completed conditional-investigation rounds
    validation: Any                             # EvidenceValidation (validation.py)
    pending_actions: List[str]                  # follow-up actions planned by the validator
    stop_reason: Optional[str]                  # why investigation ended
    analysis: Any                               # verified facts + Python-approved decision
    peer_benchmark: Any                         # PeerBenchmarkResult
    final_response: Optional[GreenOpsAnalysisResponse]
    output_checks: Dict[str, Any]               # result of the final output validation
