"""Quick check: is the free Gemini model reachable and does it support structured output?"""
import os
import sys

from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI

sys.stdout.reconfigure(encoding="utf-8")


class Ping(BaseModel):
    greeting_en: str
    greeting_ar: str


if not os.getenv("GOOGLE_API_KEY"):
    sys.exit("GOOGLE_API_KEY is not set in this terminal.")

candidates = [os.getenv("GREENOPS_LLM_MODEL")] if os.getenv("GREENOPS_LLM_MODEL") else [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]

for name in candidates:
    print(f"\n--- testing {name} ---")
    try:
        llm = ChatGoogleGenerativeAI(model=name, temperature=0)
        result = llm.with_structured_output(Ping).invoke(
            "Return a short friendly greeting in English and in Arabic."
        )
        print("OK  :", result)
    except Exception as exc:  # noqa: BLE001
        print("FAIL:", type(exc).__name__, "-", str(exc)[:300])