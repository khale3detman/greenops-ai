"""LangGraph orchestration with evidence-aware conditional investigation."""
import logging
from functools import lru_cache
from time import perf_counter
from typing import Callable
from langgraph.graph import END, START, StateGraph
from shared.schemas import GreenOpsAnalysisResponse, MLAnomalyOutput
from agentic_system.state import GreenOpsState
from agentic_system.investigation import investigation_node, retry_investigation_node
from agentic_system.evidence_validation import validate_evidence
from agentic_system.analysis import analysis_node
from agentic_system.reporting import reporting_node
from agentic_system import config
logger = logging.getLogger("greenops_agents")

def _timed_node(name: str, node: Callable):
    def wrapped(state: GreenOpsState):
        started = perf_counter()
        try: return node(state)
        except Exception:
            logger.exception("Workflow node '%s' failed", name); raise
        finally: logger.info("Workflow node '%s' completed in %.3f seconds", name, perf_counter()-started)
    return wrapped

def _validate_node(state: GreenOpsState) -> GreenOpsState:
    return {"validation": validate_evidence(state["evidence"])}

def _should_retry(state: GreenOpsState) -> str:
    validation = state.get("validation", {})
    round_no = state.get("investigation_round", 0)
    if validation.get("retryable_tools") and round_no < config.MAX_INVESTIGATION_ROUNDS:
        return "retry_investigation"
    if "meter_history" in validation.get("missing_evidence", []) and round_no < config.MAX_INVESTIGATION_ROUNDS:
        return "retry_investigation"
    return "analysis"

@lru_cache(maxsize=1)
def build_greenops_graph():
    builder = StateGraph(GreenOpsState)
    nodes = {"investigation": investigation_node, "validation": _validate_node,
        "retry_investigation": retry_investigation_node, "analysis": analysis_node, "reporting": reporting_node}
    for name, node in nodes.items(): builder.add_node(name, _timed_node(name, node))
    builder.add_edge(START, "investigation")
    builder.add_edge("investigation", "validation")
    builder.add_conditional_edges("validation", _should_retry, {"retry_investigation": "retry_investigation", "analysis": "analysis"})
    builder.add_edge("retry_investigation", "validation")
    builder.add_edge("analysis", "reporting")
    builder.add_edge("reporting", END)
    return builder.compile()

def run_greenops_pipeline(ml_data: MLAnomalyOutput) -> GreenOpsAnalysisResponse:
    started = perf_counter()
    try:
        result = build_greenops_graph().invoke({"ml_data": ml_data})
        response = result.get("final_response")
        if response is None: raise RuntimeError("GreenOps pipeline completed without producing a final response")
        return response if isinstance(response, GreenOpsAnalysisResponse) else GreenOpsAnalysisResponse.model_validate(response)
    except Exception:
        logger.exception("GreenOps pipeline failed"); raise
    finally:
        logger.info("GreenOps pipeline total execution time: %.3f seconds", perf_counter()-started)
