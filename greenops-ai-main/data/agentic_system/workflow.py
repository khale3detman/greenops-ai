"""LangGraph orchestration for the GreenOps AI agentic pipeline."""

from langgraph.graph import END, START, StateGraph
from functools import lru_cache
from shared.schemas import GreenOpsAnalysisResponse, MLAnomalyOutput

from agentic_system.state import GreenOpsState
from agentic_system.investigation import investigation_node
from agentic_system.analysis import analysis_node
from agentic_system.reporting import reporting_node

@lru_cache(maxsize=1)
def build_greenops_graph():
    """Build and compile the complete GreenOps agent workflow."""

    builder = StateGraph(GreenOpsState)

    builder.add_node("investigation", investigation_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("reporting", reporting_node)

    builder.add_edge(START, "investigation")
    builder.add_edge("investigation", "analysis")
    builder.add_edge("analysis", "reporting")
    builder.add_edge("reporting", END)

    return builder.compile()


def run_greenops_pipeline(
    ml_data: MLAnomalyOutput,
) -> GreenOpsAnalysisResponse:
    """Run the complete pipeline and return the final structured response."""

    app = build_greenops_graph()

    result = app.invoke({"ml_data": ml_data})

    response = result.get("final_response")

    if response is None:
        raise RuntimeError(
            "GreenOps pipeline completed without producing a final response."
        )

    if isinstance(response, GreenOpsAnalysisResponse):
        return response

    return GreenOpsAnalysisResponse.model_validate(response)
