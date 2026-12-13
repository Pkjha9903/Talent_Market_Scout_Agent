"""Deterministic normalization, deduplication, relevance, and broadening."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import date, datetime
from typing import Any, Iterable

from models import JobPosting, SearchPlan

_CURRENCY_BY_COUNTRY = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR",
    "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR",
    "fr": "EUR", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR",
    "nz": "NZD", "pl": "PLN", "sg": "SGD", "za": "ZAR",
}
_STOPWORDS = {"and", "or", "the", "a", "an", "of", "for", "to", "in", "with"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _value(raw: Any, *keys: str) -> Any:
    """Read the first present value from dict-like or model-like inputs."""
    for key in keys:
        if isinstance(raw, dict) and key in raw:
            value = raw[key]
            if value is not None and value != "":
                return value
        if hasattr(raw, key):
            value = getattr(raw, key)
            if value is not None and value != "":
                return value
    return None


def _display(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("display_name") or value.get("name")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _salary(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _period(value: Any) -> str | None:
    if value is None:
        return None
    key = re.sub(r"[^a-z]", "", str(value).lower())
    aliases = {
        "hour": "hourly", "hourly": "hourly", "hr": "hourly", "perhour": "hourly",
        "day": "daily", "daily": "daily", "perday": "daily",
        "week": "weekly", "weekly": "weekly", "perweek": "weekly",
        "month": "monthly", "monthly": "monthly", "permonth": "monthly",
        "year": "annual", "yearly": "annual", "annual": "annual",
        "annually": "annual", "peryear": "annual", "pa": "annual",
    }
    return aliases.get(key)


def _date(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.date().isoformat()
    except ValueError:
        try:
            return date.fromisoformat(text[:10]).isoformat()
        except ValueError:
            return None


def _fingerprint(title: str, company: str | None, location: str | None, url: str | None) -> str:
    # Include URL when present so separate vacancies at the same employer,
    # with the same title and location, remain distinct.
    parts = [title, company or "", location or "", url or ""]
    normalized = "|".join(" ".join(part.lower().split()) for part in parts)
    return "fallback-" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


def normalize_posting(raw: JobPosting | dict[str, Any], country: str | None = None) -> JobPosting | None:
    """Convert Adzuna-like data into the shared typed posting schema.

    Adzuna documents salary amounts as local-currency values but does not
    return an explicit ISO currency or salary period in its Search response.
    Currency is therefore mapped from the documented country code; period is
    kept unknown unless the source includes it.
    """
    title = _display(_value(raw, "title"))
    if not title:
        return None
    company = _display(_value(raw, "company", "employer"))
    location = _display(_value(raw, "location"))
    description = _display(_value(raw, "description_snippet", "description")) or ""
    url = _display(_value(raw, "url", "redirect_url"))
    posting_id = _display(_value(raw, "id", "job_id"))
    country_code = (country or _display(_value(raw, "country")) or "").lower()

    salary = _value(raw, "salary")
    salary_min = _salary(_value(raw, "salary_min"))
    salary_max = _salary(_value(raw, "salary_max"))
    if salary_min is None:
        salary_min = _salary(_value(salary, "min"))
    if salary_max is None:
        salary_max = _salary(_value(salary, "max"))

    currency = _display(_value(raw, "salary_currency", "currency"))
    if currency is None:
        currency = _display(_value(salary, "currency"))
    if currency:
        currency = currency.upper()
        if not re.fullmatch(r"[A-Z]{3}", currency):
            currency = None
    else:
        currency = _CURRENCY_BY_COUNTRY.get(country_code)

    period = _period(_value(raw, "salary_period", "period"))
    if period is None:
        period = _period(_value(salary, "period"))

    posting_date = _date(_value(raw, "created", "posting_date", "date_posted"))
    posting_id = posting_id or _fingerprint(title, company, location, url)
    try:
        return JobPosting(
            id=posting_id,
            title=title,
            company=company,
            location=location,
            created=posting_date,
            salary_min=salary_min,
            salary_max=salary_max,
            salary_currency=currency,
            salary_period=period,
            contract_time=_display(_value(raw, "contract_time", "contract_type")),
            url=url,
            description_snippet=description,
            country=country_code,
        )
    except (TypeError, ValueError):
        return None


def deduplicate_postings(postings: Iterable[JobPosting | dict[str, Any]]) -> list[JobPosting]:
    """Keep first occurrence per stable source ID or deterministic fallback key."""
    unique: dict[str, JobPosting] = {}
    for raw in postings:
        posting = normalize_posting(raw)
        if posting is None:
            continue
        key = posting.id
        if key.startswith("fallback-"):
            key = _fingerprint(posting.title, posting.company, posting.location, posting.url)
        unique.setdefault(key, posting)
    return list(unique.values())


def _tokens(value: str | None) -> set[str]:
    tokens = {token for token in _TOKEN_RE.findall((value or "").lower()) if token not in _STOPWORDS}
    if {"back", "end"}.issubset(tokens):
        tokens.difference_update({"back", "end"})
        tokens.add("backend")
    if {"front", "end"}.issubset(tokens):
        tokens.difference_update({"front", "end"})
        tokens.add("frontend")
    if "engineer" in tokens or "developer" in tokens:
        tokens.difference_update({"engineer", "developer"})
        tokens.add("engineering")
    return tokens


def is_relevant(posting: JobPosting, *, role: str, location: str) -> bool:
    """Require meaningful title overlap and a location match in the posting."""
    role_tokens = _tokens(role)
    title_tokens = _tokens(posting.title)
    if not role_tokens or not title_tokens:
        return False
    role_overlap = len(role_tokens & title_tokens)
    minimum_overlap = max(1, math.ceil(len(role_tokens) * 0.67))
    if role_overlap < minimum_overlap:
        return False

    target_location = _tokens(location)
    posting_location = _tokens(posting.location)
    if not target_location or not posting_location:
        return False
    return bool(target_location & posting_location)


def process_postings(
    postings: Iterable[JobPosting | dict[str, Any]],
    *,
    role: str,
    location: str,
    country: str | None = None,
    max_postings: int = 500,
) -> list[JobPosting]:
    """Normalize, deduplicate, filter for role/location, and cap collection."""
    normalized = [normalize_posting(posting, country) for posting in postings]
    unique = deduplicate_postings(item for item in normalized if item is not None)
    relevant = [
        posting for posting in unique
        if is_relevant(posting, role=role, location=location)
    ]
    return relevant[:max(0, max_postings)]


def title_variations(role: str) -> list[str]:
    """Return deterministic title synonyms used by up to two broader searches."""
    title = " ".join(role.split())
    lowered = title.lower()
    candidates = [title]
    substitutions = (
        ("backend", "back end"), ("frontend", "front end"),
        ("engineer", "developer"), ("developer", "engineer"),
        ("analyst", "analytics specialist"), ("scientist", "researcher"),
    )
    for source, target in substitutions:
        if source in lowered:
            def replace(match: re.Match[str]) -> str:
                return target.capitalize() if match.group(0)[:1].isupper() else target

            candidates.append(re.sub(source, replace, title, flags=re.IGNORECASE))
    # Keep a stable unique order, excluding the original title.
    return list(dict.fromkeys(candidate for candidate in candidates[1:] if candidate.lower() != lowered))


__all__ = [
    "deduplicate_postings", "is_relevant", "normalize_posting",
    "process_postings", "title_variations",
]
