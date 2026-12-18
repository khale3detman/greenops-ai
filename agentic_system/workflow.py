"""LangGraph orchestration for the GreenOps AI pipeline."""

import logging
from functools import lru_cache
from time import perf_counter
from typing import Callable
from langgraph.graph import END, START, StateGraph
from shared.schemas import GreenOpsAnalysisResponse, MLAnomalyOutput
from agentic_system.state import GreenOpsState
from agentic_system.investigation import (
    conditional_investigation_node,
    initial_investigation_node,
)
from agentic_system.validation import evidence_validation_node
from agentic_system.analysis import final_decision_node
from agentic_system.reporting import output_validation_node, reporting_node

logger = logging.getLogger("greenops_agents")

def _timed_node(name: str, node: Callable):
    """Wrap a graph node with execution-time logging."""

    def wrapped(state: GreenOpsState):
        started_at = perf_counter()

        try:
            return node(state)
        except Exception:
            logger.exception("Workflow node '%s' failed", name)
            raise
        finally:
            elapsed = perf_counter() - started_at
            logger.info(
                "Workflow node '%s' completed in %.3f seconds",
                name,
                elapsed,
            )

    return wrapped

def route_after_validation(state: GreenOpsState) -> str:
    """Conditional edge: investigate further only when the validator planned useful actions.

    The validator already enforces the round limit (it clears `pending_actions` once
    MAX_INVESTIGATION_ROUNDS is reached), so this edge can never loop forever.
    """
    if state.get("pending_actions"):
        return "conditional_investigation"
    return "final_decision"


@lru_cache(maxsize=1)
def build_greenops_graph():
    r"""Build and compile the complete GreenOps workflow.

    START -> initial_investigation -> evidence_validation
                                        |-- (more evidence possible) --> conditional_investigation
                                        |                                      \-> evidence_validation
                                        \-- (sufficient / exhausted) --> final_decision
                                              -> reporting -> output_validation -> END
    """
    builder = StateGraph(GreenOpsState)

    for name, node in (
        ("initial_investigation", initial_investigation_node),
        ("evidence_validation", evidence_validation_node),
        ("conditional_investigation", conditional_investigation_node),
        ("final_decision", final_decision_node),
        ("reporting", reporting_node),
        ("output_validation", output_validation_node),
    ):
        builder.add_node(name, _timed_node(name, node))

    builder.add_edge(START, "initial_investigation")
    builder.add_edge("initial_investigation", "evidence_validation")
    builder.add_conditional_edges(
        "evidence_validation",
        route_after_validation,
        {
            "conditional_investigation": "conditional_investigation",
            "final_decision": "final_decision",
        },
    )
    builder.add_edge("conditional_investigation", "evidence_validation")
    builder.add_edge("final_decision", "reporting")
    builder.add_edge("reporting", "output_validation")
    builder.add_edge("output_validation", END)

    return builder.compile()

def run_greenops_pipeline(
    ml_data: MLAnomalyOutput,
) -> GreenOpsAnalysisResponse:
    """Run the complete pipeline and return its structured response."""

    started_at = perf_counter()

    try:
        app = build_greenops_graph()

        result = app.invoke({
            "ml_data": ml_data,
        })

        response = result.get("final_response")

        if response is None:
            raise RuntimeError(
                "GreenOps pipeline completed without producing "
                "a final response."
            )

        if isinstance(response, GreenOpsAnalysisResponse):
            return response

        return GreenOpsAnalysisResponse.model_validate(response)

    except Exception:
        logger.exception("GreenOps pipeline failed")
        raise

    finally:
        elapsed = perf_counter() - started_at
        logger.info(
            "GreenOps pipeline total execution time: %.3f seconds",
            elapsed,
        )
