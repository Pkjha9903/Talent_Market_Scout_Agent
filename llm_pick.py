"""Gemini chat model selection for different agent tasks.

Use the low-cost model for short clarification turns and the stronger model
for market analysis and report generation. The API key is read from
``GEMINI_API_KEY`` (including a local ``.env`` file) and is never logged.
"""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


LOW_MODEL = "gemini-3.5-flash-lite"
MEDIUM_MODEL = "gemini-3.8-flash"
ModelLevel = Literal["low", "medium", "high"]


def get_llm(level: ModelLevel = "medium", *, max_retries: int = 2) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model for ``low`` or ``medium`` work.

    ``high`` is an alias for ``medium`` to make the factory convenient for
    callers that use a low/high naming scheme. Report generation should use
    ``medium`` (Gemini 3.8 Flash).
    """
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is required. Add it to the environment or local .env file."
        )

    normalized_level = level.strip().lower()
    if normalized_level == "low":
        model = os.getenv("CLARIFICATION_MODEL", LOW_MODEL).strip() or LOW_MODEL
    elif normalized_level in {"medium", "high"}:
        model = os.getenv("REPORT_MODEL", MEDIUM_MODEL).strip() or MEDIUM_MODEL
    else:
        raise ValueError("level must be 'low', 'medium', or 'high'.")

    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0,
        max_retries=max_retries,
    )


def get_low_level_llm() -> ChatGoogleGenerativeAI:
    """Return Gemini Flash-Lite for clarification and other lightweight tasks."""
    return get_llm("low")


def get_medium_level_llm() -> ChatGoogleGenerativeAI:
    """Return Gemini Flash; batch callers own their explicit retry policy."""
    return get_llm("medium", max_retries=0)


# Convenient semantic alias for report-writing call sites.
get_report_llm = get_medium_level_llm

