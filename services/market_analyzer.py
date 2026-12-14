"""Deterministic market statistics with bounded LLM skill extraction."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from typing import Any, Callable, Iterable

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from models import (
    CompensationGroup,
    CompensationStats,
    DemandStats,
    EmployerCount,
    JobPosting,
    MarketAnalysis,
    PostingDateCount,
    SkillStat,
)

logger = logging.getLogger(__name__)

SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript",
    "k8s": "Kubernetes", "google cloud": "GCP", "google cloud platform": "GCP",
    "amazon web services": "AWS", "nodejs": "Node.js", "node js": "Node.js",
    "c sharp": "C#", "c#": "C#", "c plus plus": "C++", "c++": "C++",
    "powerbi": "Power BI", "power bi": "Power BI", "ci cd": "CI/CD",
    "machine learning": "Machine Learning", "ml": "Machine Learning",
    "communication skills": "Communication", "verbal communication": "Communication",
}
CANONICAL_SKILLS = {
    "Python": ("python",), "Java": ("java",), "JavaScript": ("javascript", " js "),
    "TypeScript": ("typescript",), "Go": ("golang",), "Rust": ("rust",),
    "SQL": ("sql",), "PostgreSQL": ("postgres", "postgresql", "postgre sql"),
    "MySQL": ("mysql",), "MongoDB": ("mongodb",), "Redis": ("redis",),
    "AWS": ("aws", "amazon web services"), "Azure": ("azure",), "GCP": ("gcp", "google cloud"),
    "Docker": ("docker",), "Kubernetes": ("kubernetes", "k8s"), "Terraform": ("terraform",),
    "React": ("react",), "Node.js": ("node.js", "nodejs", "node js"),
    "Django": ("django",), "FastAPI": ("fastapi",), "Flask": ("flask",),
    "Spark": ("apache spark", "spark"), "Snowflake": ("snowflake",),
    "Databricks": ("databricks",), "Tableau": ("tableau",), "Power BI": ("power bi", "powerbi"),
    "Excel": ("excel",), "Git": ("git",), "CI/CD": ("ci/cd", "continuous integration"),
    "Agile": ("agile",), "Communication": ("communication",),
    "Project Management": ("project management",), "Leadership": ("leadership",),
    "Problem Solving": ("problem solving",),
}
_TOKEN_ESTIMATE_CHARS = 4


class PostingSkills(BaseModel):
    model_config = ConfigDict(extra="forbid")
    posting_id: str = Field(min_length=1)
    skills: list[str] = Field(default_factory=list)


class SkillBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[PostingSkills]


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return min(maximum, max(minimum, value))


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _text_tokens(postings: list[JobPosting], description_chars: int) -> list[dict[str, str]]:
    return [
        {
            "posting_id": posting.id[:200],
            "title": posting.title[:200],
            "description": posting.description_snippet[:description_chars],
        }
        for posting in postings
    ]


def estimate_input_tokens(postings: list[JobPosting], description_chars: int) -> int:
    """Conservative character-based token estimate including prompt overhead."""
    serialized = json.dumps(_text_tokens(postings, description_chars), ensure_ascii=False)
    return math.ceil((len(serialized) + 1200) / _TOKEN_ESTIMATE_CHARS)


def make_batches(
    postings: list[JobPosting], *, batch_size: int, token_budget: int, description_chars: int
) -> list[list[JobPosting]]:
    """Greedily pack postings under both count and estimated token limits."""
    batches: list[list[JobPosting]] = []
    current: list[JobPosting] = []
    for posting in postings:
        candidate = [*current, posting]
        if current and (
            len(candidate) > batch_size
            or estimate_input_tokens(candidate, description_chars) > token_budget
        ):
            batches.append(current)
            current = [posting]
        else:
            current = candidate
        if estimate_input_tokens(current, description_chars) > token_budget:
            # Only possible with an extremely long title or tiny custom budget;
            # keep the batch bounded and leave a useful diagnostic to caller.
            raise ValueError(f"Posting {posting.id} cannot fit within LLM_TOKEN_BUDGET.")
    if current:
        batches.append(current)
    return batches


def _canonical_skill(skill: str) -> str | None:
    normalized = " ".join(re.sub(r"[^a-z0-9+#/.]", " ", skill.lower()).split())
    if not normalized:
        return None
    alias = SKILL_ALIASES.get(normalized)
    if alias:
        return alias
    for canonical, aliases in CANONICAL_SKILLS.items():
        if normalized == canonical.lower() or normalized in {a.lower() for a in aliases}:
            return canonical
    # Preserve useful model-extracted skills in readable form while avoiding
    # unbounded phrases. The structured LLM prompt asks for concise labels.
    if len(normalized) > 50:
        return None
    return normalized.title()


def _deterministic_skills(posting: JobPosting) -> list[str]:
    text = f" {posting.title.lower()} {posting.description_snippet.lower()} "
    found = []
    for canonical, aliases in CANONICAL_SKILLS.items():
        if any(
            re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text)
            for alias in aliases
        ):
            found.append(canonical)
    return found


def _extract_batch_with_llm(llm: Any, postings: list[JobPosting], chars: int) -> SkillBatchResponse:
    structured = llm.with_structured_output(SkillBatchResponse)
    payload = _text_tokens(postings, chars)
    prompt = (
        "Extract only skills explicitly supported by each job title or description. "
        "Include technical skills and relevant professional skills. Return each supplied posting_id "
        "exactly once and do not add IDs. Normalize aliases such as Postgres to PostgreSQL. "
        "Do not infer skills from the job title alone unless it explicitly names a skill. "
        f"Input postings: {json.dumps(payload, ensure_ascii=False)}"
    )
    # process_one validates all extractor responses in one shared place.
    return structured.invoke(prompt)


def _percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _annual_value(posting: JobPosting) -> float | None:
    amounts = [value for value in (posting.salary_min, posting.salary_max) if value is not None]
    if not amounts:
        return None
    period = (posting.salary_period or "").lower()
    multiplier = {
        "annual": 1.0,
        "yearly": 1.0,
        "monthly": 12.0,
        "weekly": 52.0,
        "daily": 260.0,
        "hourly": 2080.0,
    }.get(period)
    if multiplier is None:
        return None
    return (sum(amounts) / len(amounts)) * multiplier


def _compensation(postings: list[JobPosting]) -> CompensationStats:
    by_currency: dict[str | None, list[JobPosting]] = defaultdict(list)
    disclosed_ids: set[str] = set()
    for posting in postings:
        disclosed = posting.salary_min is not None or posting.salary_max is not None
        if disclosed:
            disclosed_ids.add(posting.id)
            by_currency[posting.salary_currency].append(posting)
    groups: list[CompensationGroup] = []
    for currency, salary_postings in sorted(by_currency.items(), key=lambda item: item[0] or "UNKNOWN"):
        annual_values: list[tuple[str, float]] = []
        for posting in salary_postings:
            annual = _annual_value(posting)
            if annual is not None and currency:
                annual_values.append((posting.id, annual))
        values = [value for _, value in annual_values]
        p25 = _percentile(values, 0.25)
        p75 = _percentile(values, 0.75)
        usable_ids = [posting_id for posting_id, _ in annual_values]
        groups.append(CompensationGroup(
            currency=currency,
            disclosed_count=len(salary_postings),
            usable_count=len(values),
            disclosure_share=(len(salary_postings) / len(postings)) if postings else None,
            median_annual=_percentile(values, 0.5),
            p25_annual=p25,
            p75_annual=p75,
            excluded_unusable_count=len(salary_postings) - len(values),
            posting_ids=usable_ids,
            disclosed_posting_ids=sorted(posting.id for posting in salary_postings),
        ))
    usable_groups = [group for group in groups if group.usable_count]
    primary = usable_groups[0] if len(usable_groups) == 1 else None
    return CompensationStats(
        currency=primary.currency if primary else None,
        disclosed_count=len(disclosed_ids),
        usable_count=sum(group.usable_count for group in groups),
        disclosure_share=(len(disclosed_ids) / len(postings)) if postings else None,
        median_annual=primary.median_annual if primary else None,
        p25_annual=primary.p25_annual if primary else None,
        p75_annual=primary.p75_annual if primary else None,
        excluded_unusable_count=sum(group.excluded_unusable_count for group in groups),
        groups=groups,
    )


def _demand(postings: list[JobPosting], *, recent_window_days: int, as_of: date) -> DemandStats:
    employer_names: dict[str, str] = {}
    employer_counts: Counter[str] = Counter()
    employer_ids: dict[str, list[str]] = defaultdict(list)
    month_counts: Counter[str] = Counter()
    month_ids: dict[str, list[str]] = defaultdict(list)
    recent_ids: list[str] = []
    dated = 0
    recent = 0
    for posting in postings:
        if posting.company:
            key = " ".join(posting.company.lower().split())
            employer_names.setdefault(key, posting.company)
            employer_counts[key] += 1
            employer_ids[key].append(posting.id)
        if posting.created:
            try:
                published = date.fromisoformat(posting.created[:10])
            except (TypeError, ValueError):
                continue
            dated += 1
            month = published.strftime("%Y-%m")
            month_counts[month] += 1
            month_ids[month].append(posting.id)
            if as_of - timedelta(days=recent_window_days) <= published <= as_of:
                recent += 1
                recent_ids.append(posting.id)
    top_employers = [
        EmployerCount(name=employer_names[key], posting_count=employer_counts[key], posting_ids=sorted(employer_ids[key]))
        for key in sorted(employer_counts, key=lambda value: (-employer_counts[value], value))[:5]
    ]
    return DemandStats(
        relevant_postings=len(postings),
        named_employer_count=len(employer_counts),
        dated_postings=dated,
        recent_postings=recent if dated else None,
        recent_window_days=recent_window_days,
        top_employers=top_employers,
        recent_posting_ids=sorted(recent_ids),
        date_distribution=[
            PostingDateCount(month=month, posting_count=count, posting_ids=sorted(month_ids[month]))
            for month, count in sorted(month_counts.items())
        ],
    )


def analyze_market(
    postings: Iterable[JobPosting],
    *,
    skill_llm: Any = None,
    skill_extractor: Callable[[list[JobPosting]], SkillBatchResponse | dict[str, Any]] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    as_of: date | None = None,
) -> tuple[MarketAnalysis, dict[str, Any]]:
    """Calculate final stats from unique postings and extract skills in batches.

    Confidence interpretation thresholds live in report_generation.py:
    fewer than 8 supporting postings is Low, 8-19 Medium, and 20+ High.
    """
    load_dotenv(override=False)
    unique = {posting.id: posting for posting in postings}
    records = list(unique.values())
    batch_size = _env_int("LLM_BATCH_SIZE", 25, 1, 100)
    token_budget = _env_int("LLM_TOKEN_BUDGET", 8000, 1000, 100000)
    description_chars = _env_int("LLM_DESCRIPTION_CHARS", 400, 80, 2000)
    max_concurrency = _env_int("LLM_MAX_CONCURRENCY", 1, 1, 8)
    max_retries = _env_int("LLM_MAX_RETRIES", 1, 0, 5)
    retry_backoff = min(60.0, max(0.0, _env_float("LLM_RETRY_BACKOFF_SECONDS", 1.0)))
    batches = make_batches(
        records,
        batch_size=batch_size,
        token_budget=token_budget,
        description_chars=description_chars,
    )
    skills_by_id: dict[str, set[str]] = {}
    failed_batches: list[int] = []
    errors: list[str] = []
    totals = {"llm_calls": 0, "llm_retries": 0}

    def process_one(index: int, batch: list[JobPosting]) -> tuple[int, dict[str, set[str]], int, int, str | None]:
        call_count = retry_count = 0
        expected_ids = {posting.id for posting in batch}
        if skill_extractor is None and skill_llm is None:
            return index, {p.id: set(_deterministic_skills(p)) for p in batch}, 0, 0, "No LLM supplied; deterministic skill dictionary fallback used."
        last_error = ""
        for attempt in range(max_retries + 1):
            if attempt and retry_backoff:
                time.sleep(min(60.0, retry_backoff * (2 ** (attempt - 1))))
            call_count += 1
            if attempt:
                retry_count += 1
            try:
                response = (
                    skill_extractor(batch)
                    if skill_extractor is not None
                    else _extract_batch_with_llm(skill_llm, batch, description_chars)
                )
                validated = response if isinstance(response, SkillBatchResponse) else SkillBatchResponse.model_validate(response)
                results: dict[str, set[str]] = {}
                for item in validated.results:
                    if item.posting_id not in expected_ids:
                        continue
                    canonical = {
                        skill for skill in (_canonical_skill(raw) for raw in item.skills)
                        if skill is not None
                    }
                    results[item.posting_id] = canonical
                if expected_ids - results.keys():
                    raise ValueError("structured batch response omitted posting IDs")
                return index, results, call_count, retry_count, None
            except Exception as exc:
                last_error = type(exc).__name__
                logger.warning("Skill batch %d failed attempt=%d error=%s", index, attempt + 1, last_error)
        fallback = {p.id: set(_deterministic_skills(p)) for p in batch}
        return index, fallback, call_count, retry_count, last_error or "unknown error"

    batch_results: dict[int, dict[str, set[str]]] = {}
    if batches:
        with ThreadPoolExecutor(max_workers=min(max_concurrency, len(batches))) as pool:
            futures = [pool.submit(process_one, index, batch) for index, batch in enumerate(batches, 1)]
            completed = 0
            for future in as_completed(futures):
                index, result, calls, retries, error = future.result()
                completed += 1
                batch_results[index] = result
                totals["llm_calls"] += calls
                totals["llm_retries"] += retries
                if error:
                    failed_batches.append(index)
                    errors.append(f"Skill extraction batch {index} incomplete ({error}); deterministic dictionary fallback used.")
                if progress_callback is not None:
                    progress_callback(completed, len(batches))
    for result in batch_results.values():
        skills_by_id.update(result)

    skill_counts: Counter[str] = Counter()
    skill_posting_ids: dict[str, list[str]] = defaultdict(list)
    for posting in records:
        for skill in sorted(skills_by_id.get(posting.id, set())):
            skill_counts[skill] += 1
            skill_posting_ids[skill].append(posting.id)
    skills = [
        SkillStat(
            skill=skill,
            posting_count=count,
            percentage=round((count / len(records) * 100), 1) if records else 0,
            posting_ids=sorted(skill_posting_ids[skill]),
        )
        for skill, count in sorted(skill_counts.items(), key=lambda item: (-item[1], item[0]))
    ]

    analysis = MarketAnalysis(
        demand=_demand(
            records,
            recent_window_days=_env_int("RECENT_WINDOW_DAYS", 14, 1, 90),
            as_of=as_of or date.today(),
        ),
        compensation=_compensation(records),
        skills=skills,
        posting_ids=[posting.id for posting in records],
        skills_complete=not failed_batches,
        failed_skill_batches=sorted(failed_batches),
        batch_count=len(batches),
    )
    return analysis, {
        **totals,
        "batch_count": len(batches),
        "failed_batches": sorted(failed_batches),
        "errors": errors,
        "postings_analyzed": len(records),
        "skill_analysis_complete": not failed_batches,
    }


__all__ = [
    "PostingSkills", "SkillBatchResponse", "analyze_market",
    "estimate_input_tokens", "make_batches",
]
