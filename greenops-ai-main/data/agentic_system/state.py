"""Shared state that flows through the LangGraph workflow."""
from typing import Any, Dict, List, Optional, TypedDict

from shared.schemas import GreenOpsAnalysisResponse, InvestigationStep, MLAnomalyOutput


class GreenOpsState(TypedDict, total=False):
    ml_data: MLAnomalyOutput                    # input from the ML model
    evidence: Dict[str, Any]                    # raw tool outputs, keyed by tool name
    investigation_steps: List[InvestigationStep]
    analysis: Any                               # verified facts (added in a later step)
    peer_benchmark: Any                         # PeerBenchmarkResult (added in a later step)
    final_response: Optional[GreenOpsAnalysisResponse]