"""Bounded Adzuna job search client and LangChain tool.

The endpoint and query parameter names follow Adzuna's official Search ads
documentation: GET /v1/api/jobs/{country}/search/{page}.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from config import load_settings
from models import JobPosting, SearchPlan
from services.job_processor import normalize_posting as normalize_job_posting, process_postings

logger = logging.getLogger(__name__)

_semaphore_lock = threading.Lock()
_request_semaphore: threading.BoundedSemaphore | None = None
_request_semaphore_size = 0


class JobsAPIError(RuntimeError):
    """Base class for Adzuna integration failures."""


class JobsAPIAuthError(JobsAPIError):
    """Credentials were rejected by Adzuna."""


class JobsAPIRateLimitError(JobsAPIError):
    """Adzuna continued returning HTTP 429 after the retry budget."""


class JobsAPIResponseError(JobsAPIError):
    """Adzuna returned an invalid or unsuccessful response."""


class JobsSearchInput(BaseModel):
    """Validated structured arguments for one Adzuna job search."""

    title: str = Field(min_length=1, description="Job title or keyword query.")
    location: str = Field(min_length=1, description="City, region, or location text.")
    country: str = Field(min_length=2, max_length=2, description="Adzuna country code, e.g. gb, us, in.")
    page: int = Field(default=1, ge=1, description="1-based page number.")
    max_days_old: int | None = Field(default=30, ge=1, description="Only include jobs posted in this many days.")
    title_variants: list[str] = Field(default_factory=list, description="Optional additional title keywords for a broadened search.")
    target_count: int = Field(default=25, ge=1, le=500, description="Maximum relevant unique postings to return.")
    salary_min: int | None = Field(default=None, ge=0, description="Optional minimum annual salary in local currency.")
    salary_max: int | None = Field(default=None, ge=0, description="Optional maximum annual salary in local currency.")

    @field_validator("country")
    @classmethod
    def normalize_country(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {
            "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
            "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
        }:
            raise ValueError("country must be an Adzuna-supported country code")
        return normalized

    @field_validator("title", "location")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("value cannot be blank")
        return normalized


def _get_semaphore(limit: int) -> threading.BoundedSemaphore:
    global _request_semaphore, _request_semaphore_size
    with _semaphore_lock:
        if _request_semaphore is None or _request_semaphore_size != limit:
            _request_semaphore = threading.BoundedSemaphore(limit)
            _request_semaphore_size = limit
        return _request_semaphore


def _credentials() -> tuple[str, str]:
    load_dotenv(override=False)
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        # Config loader provides consistent credential validation without
        # exposing either credential in exception text or logs.
        raise JobsAPIAuthError("ADZUNA_APP_ID and ADZUNA_APP_KEY are required.")
    return app_id, app_key


def _retry_delay(response: httpx.Response | None, attempt: int, base: float) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(60.0, max(0.0, float(retry_after)))
            except ValueError:
                try:
                    return min(60.0, max(0.0, (parsedate_to_datetime(retry_after).timestamp() - time.time())))
                except (TypeError, ValueError, OverflowError):
                    pass
    return min(60.0, base * (2**attempt))


def _request_page(
    *, plan: SearchPlan, page: int, salary_min: int | None, salary_max: int | None,
) -> dict[str, Any]:
    settings = load_settings()
    app_id, app_key = _credentials()
    params: dict[str, str | int] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": settings.adzuna_results_per_page,
        "what": plan.query,
        "where": plan.where,
        "max_days_old": plan.max_days_old,
        "content-type": "application/json",
    }
    if salary_min is not None:
        params["salary_min"] = salary_min
    if salary_max is not None:
        params["salary_max"] = salary_max
    if plan.query_or:
        params["what_or"] = plan.query_or

    endpoint = f"https://api.adzuna.com/v1/api/jobs/{plan.country}/search/{page}"
    semaphore = _get_semaphore(settings.adzuna_max_concurrency)
    for attempt in range(settings.adzuna_max_retries + 1):
        response: httpx.Response | None = None
        logger.info("Adzuna request attempt=%d page=%d", attempt + 1, page)
        try:
            with semaphore:
                response = httpx.get(endpoint, params=params, timeout=settings.adzuna_timeout_seconds)
            logger.info("Adzuna response page=%d status=%d", page, response.status_code)
            if response.status_code in (401, 403):
                raise JobsAPIAuthError(f"Adzuna rejected credentials (HTTP {response.status_code}).")
            if response.status_code == 429:
                if attempt >= settings.adzuna_max_retries:
                    raise JobsAPIRateLimitError("Adzuna rate limit persisted after the retry limit.")
                delay = _retry_delay(response, attempt, settings.adzuna_backoff_base_seconds)
                logger.warning("Adzuna rate limited page=%d; retrying after %.2fs", page, delay)
                time.sleep(delay)
                continue
            if response.status_code == 408 or response.status_code >= 500:
                if attempt >= settings.adzuna_max_retries:
                    raise JobsAPIResponseError(f"Adzuna transient server error (HTTP {response.status_code}).")
                delay = _retry_delay(response, attempt, settings.adzuna_backoff_base_seconds)
                logger.warning("Adzuna server error page=%d status=%d retry_in=%.2fs", page, response.status_code, delay)
                time.sleep(delay)
                continue
            if response.is_error:
                raise JobsAPIResponseError(f"Adzuna request failed (HTTP {response.status_code}).")
            try:
                payload = response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                raise JobsAPIResponseError("Adzuna returned invalid JSON.") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise JobsAPIResponseError("Adzuna response did not contain a results list.")
            return payload
        except JobsAPIAuthError:
            logger.error("Adzuna authentication failed page=%d", page)
            raise
        except JobsAPIRateLimitError:
            logger.error("Adzuna rate limit exhausted page=%d", page)
            raise
        except JobsAPIResponseError:
            logger.error("Adzuna response failed page=%d", page)
            raise
        except httpx.TransportError as exc:
            logger.warning("Adzuna network failure page=%d type=%s", page, type(exc).__name__)
            if attempt >= settings.adzuna_max_retries:
                raise JobsAPIError("Adzuna request failed after network retries.") from None
            delay = _retry_delay(None, attempt, settings.adzuna_backoff_base_seconds)
            time.sleep(delay)
    raise JobsAPIError("Adzuna request exhausted its retry budget.")


def _text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        return _text(value.get("display_name"))
    return None


def normalize_posting(raw: dict[str, Any], country: str) -> JobPosting | None:
    """Normalize one documented Adzuna result; skip entries without id/title."""
    if not isinstance(raw, dict):
        return None
    identifier = raw.get("id")
    title = _text(raw.get("title"))
    if identifier is None or title is None:
        logger.warning("Skipping Adzuna result missing id or title")
        return None
    def salary(field: str) -> float | None:
        value = raw.get(field)
        if value is None or value == "":
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            logger.warning("Ignoring invalid Adzuna salary field=%s id=%s", field, identifier)
            return None
        if not math.isfinite(number) or number <= 0:
            logger.warning("Ignoring invalid Adzuna salary field=%s id=%s", field, identifier)
            return None
        return number

    salary_min = salary("salary_min")
    salary_max = salary("salary_max")
    try:
        posting = JobPosting(
            id=str(identifier),
            title=title,
            company=_text(raw.get("company")),
            location=_text(raw.get("location")),
            created=_text(raw.get("created")),
            salary_min=salary_min,
            salary_max=salary_max,
            contract_time=_text(raw.get("contract_time")) or _text(raw.get("contract_type")),
            url=_text(raw.get("redirect_url")),
            description_snippet=_text(raw.get("description")) or "",
            country=country,
        )
        return normalize_job_posting(posting, country)
    except (TypeError, ValueError) as exc:
        logger.warning("Skipping invalid Adzuna result id=%s type=%s", identifier, type(exc).__name__)
        return None


def fetch_job_postings(
    plan: SearchPlan,
    *,
    salary_min: int | None = None,
    salary_max: int | None = None,
    start_page: int = 1,
    max_pages: int | None = None,
) -> list[JobPosting]:
    """Fetch a bounded number of Adzuna pages and deduplicate by posting id."""
    settings = load_settings()
    app_id, app_key = _credentials()
    del app_id, app_key  # Validate early; request method reads credentials privately.
    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        raise ValueError("salary_min cannot exceed salary_max")
    if start_page < 1:
        raise ValueError("start_page must be at least 1")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be at least 1")
    page_limit = min(max_pages if max_pages is not None else settings.adzuna_max_pages, settings.adzuna_max_pages)
    page_limit = max(1, page_limit)
    collected: dict[str, JobPosting] = {}
    target_count = min(plan.target_count, settings.adzuna_max_postings)

    def target_reached() -> bool:
        relevant = process_postings(
            collected.values(),
            role=plan.query,
            location=plan.where,
            country=plan.country,
            max_postings=settings.adzuna_max_postings,
        )
        return len(relevant) >= target_count

    # Fetch page one first so invalid credentials and empty searches do not
    # trigger a fan-out of requests that cannot produce useful results.
    first = _request_page(
        plan=plan,
        page=start_page,
        salary_min=salary_min,
        salary_max=salary_max,
    )
    if not first["results"]:
        return []
    for raw in first["results"]:
        posting = normalize_posting(raw, plan.country)
        if posting is not None:
            collected.setdefault(posting.id, posting)
    if not target_reached() and page_limit > 1:
        pages = list(range(start_page + 1, start_page + page_limit))
        concurrency = min(settings.adzuna_max_concurrency, len(pages))
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(
                    _request_page,
                    plan=plan,
                    page=page,
                    salary_min=salary_min,
                    salary_max=salary_max,
                ): page
                for page in pages
            }
            try:
                for future in as_completed(futures):
                    payload = future.result()
                    for raw in payload["results"]:
                        posting = normalize_posting(raw, plan.country)
                        if posting is not None:
                            collected.setdefault(posting.id, posting)
                    if target_reached():
                        for pending in futures:
                            pending.cancel()
                        break
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
    return list(collected.values())[: settings.adzuna_max_postings]


@tool("search_adzuna_jobs", args_schema=JobsSearchInput)
def search_adzuna_jobs(
    title: str,
    location: str,
    country: str,
    page: int = 1,
    max_days_old: int | None = 30,
    title_variants: list[str] | None = None,
    target_count: int = 25,
    salary_min: int | None = None,
    salary_max: int | None = None,
) -> list[dict[str, Any]]:
    """Search Adzuna for real job ads and return normalized posting fields.

    Call only when job title, location, and Adzuna country code are known.
    Date recency and salary bounds are optional filters. The page count is
    bounded by ADZUNA_MAX_PAGES and the total result limit by configuration.
    """
    if not title.strip() or not location.strip() or len(country.strip()) != 2:
        return []
    plan = SearchPlan(
        titles=[title],
        country=country,
        where=location,
        max_days_old=max_days_old or 30,
        target_count=target_count,
        query=title,
        query_or=" ".join(title_variants) if title_variants else None,
    )
    postings = fetch_job_postings(
        plan,
        salary_min=salary_min,
        salary_max=salary_max,
        start_page=page,
    )
    return [posting.model_dump(mode="json") for posting in postings]


def bind_jobs_tool(llm: Any) -> Any:
    """Bind the structured Adzuna tool to a LangChain chat model."""
    return llm.bind_tools([search_adzuna_jobs])


def run_tool_calls(
    llm: Any,
    prompt: str,
    *,
    required: bool = True,
    target_count: int | None = None,
    event_callback: Callable[[dict[str, str]], None] | None = None,
    argument_overrides: dict[str, Any] | None = None,
) -> list[JobPosting]:
    """Let the model choose whether to call the jobs tool, then execute calls.

    Missing title/location/country context never triggers a tool call. If the
    model elects not to call the tool, this returns an empty list rather than
    inventing results.
    """
    if not prompt.strip():
        return []
    if event_callback:
        event_callback({"stage": "Gemini request", "message": prompt})
    bound = bind_jobs_tool(llm)
    message = bound.invoke(prompt)
    calls = getattr(message, "tool_calls", None) or []
    if not calls:
        if event_callback:
            content = getattr(message, "content", "")
            event_callback({
                "stage": "Gemini response",
                "message": str(content)[:1200] if content else "No tool call was requested.",
            })
        if required:
            logger.info("Gemini did not request the Adzuna jobs tool")
        return []
    postings: dict[str, JobPosting] = {}
    if len(calls) > 1:
        logger.info("Ignoring additional model jobs-tool calls to keep search bounded")
    for call in calls[:1]:
        if call.get("name") != search_adzuna_jobs.name:
            continue
        args = call.get("args") or {}
        model_args = dict(args)
        if argument_overrides:
            args.update(argument_overrides)
        if event_callback:
            event_callback({
                "stage": "Gemini tool call",
                "message": json.dumps({
                    "tool": call.get("name"),
                    "model_arguments": model_args,
                    "arguments_passed_to_tool": args,
                }, ensure_ascii=False),
            })
        if not all(str(args.get(key, "")).strip() for key in ("title", "location", "country")):
            logger.warning("Skipping jobs tool call with missing required arguments")
            if event_callback:
                event_callback({"stage": "Tool validation", "message": "Skipped: title, location, and country are required."})
            continue
        if target_count is not None:
            args["target_count"] = max(1, min(500, target_count))
        for raw in search_adzuna_jobs.invoke(args):
            posting = JobPosting.model_validate(raw)
            postings.setdefault(posting.id, posting)
    if event_callback:
        sample = [
            {
                "id": posting.id,
                "title": posting.title,
                "company": posting.company,
                "location": posting.location,
                "salary_min": posting.salary_min,
                "salary_max": posting.salary_max,
                "salary_currency": posting.salary_currency,
                "url": posting.url,
            }
            for posting in list(postings.values())[:10]
        ]
        event_callback({
            "stage": "Adzuna tool response",
            "message": json.dumps({"count": len(postings), "sample": sample}, ensure_ascii=False),
        })
    return list(postings.values())


__all__ = [
    "JobsAPIAuthError", "JobsAPIError", "JobsAPIRateLimitError",
    "JobsAPIResponseError", "JobsSearchInput", "bind_jobs_tool",
    "fetch_job_postings", "normalize_posting", "run_tool_calls",
    "search_adzuna_jobs",
]
