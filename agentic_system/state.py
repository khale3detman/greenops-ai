"""Shared state flowing through the LangGraph workflow."""
from typing import Any, Dict, List, Optional, TypedDict
from shared.schemas import GreenOpsAnalysisResponse, InvestigationStep, MLAnomalyOutput

class GreenOpsState(TypedDict, total=False):
    ml_data: MLAnomalyOutput
    evidence: Dict[str, Any]
    investigation_steps: List[InvestigationStep]
    validation: Dict[str, Any]
    investigation_round: int
    analysis: Any
    peer_benchmark: Any
    final_response: Optional[GreenOpsAnalysisResponse]
