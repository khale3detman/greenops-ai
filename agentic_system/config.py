"""Heuristic thresholds and LLM factory."""
import os

# Heuristic thresholds
EXTREME_HEAT_C = 33.0
EXTREME_COLD_C = 5.0
PEER_TOLERANCE_PCT = 12.0
MINOR_DEVIATION_PCT = 15.0
SUDDEN_JUMP_PCT = 25.0
MIN_RELIABLE_PEERS = 2

# Deterministic investigation controls
MAX_INVESTIGATION_ROUNDS = 1
INITIAL_HISTORY_LIMIT = 12
EXPANDED_HISTORY_LIMIT = 48
# Number of additional attempts after the initial tool call.
TOOL_RETRY_COUNT = 1

# LLM configuration
DEFAULT_MODEL = "gemini-3.8-flash"

LLM_MAX_ATTEMPTS = max(
    1, int(os.getenv("GREENOPS_LLM_MAX_ATTEMPTS", "2"))
)

LLM_TIMEOUT_SECONDS = max(
    5, int(os.getenv("GREENOPS_LLM_TIMEOUT", "30"))
)


def get_llm():
    """Build Gemini model with an explicit timeout and controlled retries."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=os.getenv("GREENOPS_LLM_MODEL", DEFAULT_MODEL),
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=1,
    )
