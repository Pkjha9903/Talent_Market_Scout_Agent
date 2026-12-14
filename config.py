"""Environment-backed settings.

API keys are read from the process environment or a local .env file.
This module does not call external services.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class ConfigError(Exception):
    """Raised when required settings are missing or a limit is invalid."""


class Settings(BaseModel):
    """Runtime limits and credentials.

    Search broadening, Adzuna retries, and LLM retries are separate fields
    so one budget cannot reset another.
    """

    model_config = ConfigDict(frozen=True)

    gemini_api_key: SecretStr
    clarification_model: str = "gemini-3.5-flash-lite"
    report_model: str = "gemini-3.8-flash"
    adzuna_app_id: SecretStr
    adzuna_app_key: SecretStr

    adzuna_timeout_seconds: float = Field(default=20, gt=0)
    adzuna_max_retries: int = Field(default=3, ge=0, le=5)
    adzuna_backoff_base_seconds: float = Field(default=1, gt=0)
    adzuna_max_concurrency: int = Field(default=1, ge=1, le=5)
    adzuna_max_pages: int = Field(default=5, ge=1, le=10)
    adzuna_results_per_page: int = Field(default=50, ge=1, le=50)
    adzuna_max_postings: int = Field(default=250, ge=1, le=500)

    search_target_postings: int = Field(default=25, ge=1)
    search_min_postings: int = Field(default=15, ge=1)
    search_broaden_max: int = Field(default=2, ge=0, le=2)

    llm_batch_size: int = Field(default=25, ge=1, le=200)
    llm_token_budget: int = Field(default=8000, ge=1000, le=100000)
    llm_max_concurrency: int = Field(default=1, ge=1)
    llm_max_retries: int = Field(default=1, ge=0)
    llm_retry_backoff_seconds: float = Field(default=1, ge=0)
    llm_description_chars: int = Field(default=400, ge=80)

    def public_summary(self) -> dict[str, str | int | float]:
        """Return non-secret settings for logs and the entry-point check."""
        return {
            "clarification_model": self.clarification_model,
            "report_model": self.report_model,
            "adzuna_timeout_seconds": self.adzuna_timeout_seconds,
            "adzuna_max_retries": self.adzuna_max_retries,
            "adzuna_backoff_base_seconds": self.adzuna_backoff_base_seconds,
            "adzuna_max_concurrency": self.adzuna_max_concurrency,
            "adzuna_max_pages": self.adzuna_max_pages,
            "adzuna_results_per_page": self.adzuna_results_per_page,
            "adzuna_max_postings": self.adzuna_max_postings,
            "search_target_postings": self.search_target_postings,
            "search_min_postings": self.search_min_postings,
            "search_broaden_max": self.search_broaden_max,
            "llm_batch_size": self.llm_batch_size,
            "llm_token_budget": self.llm_token_budget,
            "llm_max_concurrency": self.llm_max_concurrency,
            "llm_max_retries": self.llm_max_retries,
            "llm_retry_backoff_seconds": self.llm_retry_backoff_seconds,
            "llm_description_chars": self.llm_description_chars,
        }


def load_settings() -> Settings:
    """Load settings from the environment.

    Raises:
        ConfigError: A required key is missing, a number is malformed,
            or a limit contradicts another limit.
    """
    load_dotenv(override=False)
    missing = [
        name
        for name in ("GEMINI_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
        if not os.getenv(name, "").strip()
    ]
    if missing:
        joined = ", ".join(missing)
        raise ConfigError(f"Missing required environment variables: {joined}.")

    settings = Settings(
        gemini_api_key=SecretStr(os.environ["GEMINI_API_KEY"].strip()),
        clarification_model=_optional_str(
            "CLARIFICATION_MODEL", "gemini-3.5-flash-lite"
        ),
        report_model=_optional_str("REPORT_MODEL", "gemini-3.8-flash"),
        adzuna_app_id=SecretStr(os.environ["ADZUNA_APP_ID"].strip()),
        adzuna_app_key=SecretStr(os.environ["ADZUNA_APP_KEY"].strip()),
        adzuna_timeout_seconds=_optional_float("ADZUNA_TIMEOUT_SECONDS", 20, minimum=0, exclusive=True),
        adzuna_max_retries=_optional_int("ADZUNA_MAX_RETRIES", 3, minimum=0, maximum=5),
        adzuna_backoff_base_seconds=_optional_float(
            "ADZUNA_BACKOFF_BASE_SECONDS", 1, minimum=0, exclusive=True
        ),
        adzuna_max_concurrency=_optional_int("ADZUNA_MAX_CONCURRENCY", 1, minimum=1, maximum=5),
        adzuna_max_pages=_optional_int("ADZUNA_MAX_PAGES", 5, minimum=1, maximum=10),
        adzuna_results_per_page=_optional_int(
            "ADZUNA_RESULTS_PER_PAGE", 50, minimum=1, maximum=50
        ),
        adzuna_max_postings=_optional_int("ADZUNA_MAX_POSTINGS", 250, minimum=1, maximum=500),
        search_target_postings=_optional_int("SEARCH_TARGET_POSTINGS", 25, minimum=1),
        search_min_postings=_optional_int("SEARCH_MIN_POSTINGS", 15, minimum=1),
        search_broaden_max=_optional_int("SEARCH_BROADEN_MAX", 2, minimum=0, maximum=2),
        llm_batch_size=_optional_int("LLM_BATCH_SIZE", 25, minimum=1, maximum=200),
        llm_token_budget=_optional_int("LLM_TOKEN_BUDGET", 8000, minimum=1000, maximum=100000),
        llm_max_concurrency=_optional_int("LLM_MAX_CONCURRENCY", 1, minimum=1),
        llm_max_retries=_optional_int("LLM_MAX_RETRIES", 1, minimum=0),
        llm_retry_backoff_seconds=_optional_float(
            "LLM_RETRY_BACKOFF_SECONDS", 1, minimum=0
        ),
        llm_description_chars=_optional_int("LLM_DESCRIPTION_CHARS", 400, minimum=80),
    )
    if settings.search_min_postings > settings.search_target_postings:
        raise ConfigError("SEARCH_MIN_POSTINGS cannot exceed SEARCH_TARGET_POSTINGS.")
    if settings.search_target_postings > settings.adzuna_max_postings:
        raise ConfigError("SEARCH_TARGET_POSTINGS cannot exceed ADZUNA_MAX_POSTINGS.")
    return settings


def _optional_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _optional_int(
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise ConfigError(f"{name} must be an integer.") from exc
    _check_bounds(name, value, minimum, maximum)
    return value


def _optional_float(
    name: str,
    default: float,
    *,
    minimum: float,
    exclusive: bool = False,
) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw.strip())
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number.") from exc
    if exclusive:
        if value <= minimum:
            raise ConfigError(f"{name} must be greater than {minimum}.")
    elif value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}.")
    return value


def _check_bounds(name: str, value: int, minimum: int, maximum: int | None) -> None:
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be at most {maximum}.")
