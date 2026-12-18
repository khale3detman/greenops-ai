"""Heuristic thresholds and LLM factory."""
import os

# Heuristic thresholds
EXTREME_HEAT_C = 33.0
EXTREME_COLD_C = 5.0
PEER_TOLERANCE_PCT = 12.0
MINOR_DEVIATION_PCT = 15.0
SUDDEN_JUMP_PCT = 25.0
MIN_RELIABLE_PEERS = 2

# Evidence validation
PLAUSIBLE_TEMP_RANGE_C = (-50.0, 60.0)     # outside this range a reading is treated as corrupt
MAX_ADJACENT_GAP_HOURS = 3.0               # a "previous hourly reading" must be this close in time
MIN_HISTORY_READINGS = 3                   # fewer prior readings than this is a limitation
ML_DB_DEVIATION_TOLERANCE_PCT = 5.0        # ML input vs database deviation (percentage points)
ML_INTERNAL_DEVIATION_TOLERANCE_PCT = 2.0  # reported deviation vs actual/expected

# Dynamic investigation (deterministic, no LLM)
MAX_INVESTIGATION_ROUNDS = 2               # hard stop for conditional investigation
TOOL_RETRY_LIMIT = 1                       # retries per failed tool
HISTORY_DEFAULT_LIMIT = 12
HISTORY_EXPANDED_LIMIT = 48
FOLLOWUP_LOOKBACK_POINTS = 2               # prior observations used by follow-up checks
FOLLOWUP_MAX_LOOKBACK_HOURS = 6.0          # only recent observations are comparable
MIN_FOLLOWUP_OBSERVATIONS = 2              # fewer valid observations => inconclusive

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
