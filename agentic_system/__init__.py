"""GreenOps AI - Agentic system (LangGraph)."""
import sys
from pathlib import Path

# Make `shared` and `backend` importable no matter where the code is launched from.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))