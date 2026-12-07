"""Heuristic thresholds + LLM factory.

Thresholds mirror backend/main.py so both paths agree.
"""
import os

EXTREME_HEAT_C = 33.0          # at or above => extreme heat
EXTREME_COLD_C = 5.0           # at or below => extreme cold
PEER_TOLERANCE_PCT = 12.0      # |target - peers_avg| <= this  => "moves with its peers"
MINOR_DEVIATION_PCT = 15.0     # below this, a peer-aligned deviation is not alarming
SUDDEN_JUMP_PCT = 25.0         # jump vs previous hourly reading considered "sudden"

LLM_MAX_ATTEMPTS = 2           # 1 call + 1 retry when the structured output is bad
DEFAULT_MODEL = "gemini-3.8-flash"   # free tier (verified); override with GREENOPS_LLM_MODEL


def get_llm():
    """Build the Gemini chat model. The API key is read from GOOGLE_API_KEY.

    Switch model without touching code:  $env:GREENOPS_LLM_MODEL="gemini-3.6-flash"
    (These Gemini models ignore `temperature`, so none is set.)
    """
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=os.getenv("GREENOPS_LLM_MODEL", DEFAULT_MODEL))