"""LangGraph orchestration for the GreenOps AI pipeline."""

import logging
from functools import lru_cache
from time import perf_counter
from typing import Callable
from langgraph.graph import END, START, StateGraph
from shared.schemas import GreenOpsAnalysisResponse, MLAnomalyOutput
from agentic_system.state import GreenOpsState
from agentic_system.investigation import investigation_node
from agentic_system.analysis import analysis_node
from agentic_system.reporting import reporting_node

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

@lru_cache(maxsize=1)
def build_greenops_graph():
    """Build and compile the complete GreenOps workflow."""
    builder = StateGraph(GreenOpsState)

    builder.add_node(
        "investigation",
        _timed_node("investigation", investigation_node),
    )
    builder.add_node(
        "analysis",
        _timed_node("analysis", analysis_node),
    )
    builder.add_node(
        "reporting",
        _timed_node("reporting", reporting_node),
    )

    builder.add_edge(START, "investigation")
    builder.add_edge("investigation", "analysis")
    builder.add_edge("analysis", "reporting")
    builder.add_edge("reporting", END)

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
