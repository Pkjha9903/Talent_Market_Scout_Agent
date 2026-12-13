"""Validated structures for the hiring request, evidence, and market brief.

Graph state stores instances of these models. Nodes added later should
construct them instead of passing untyped dictionaries into the report.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Confidence = Literal["High", "Medium", "Low"]
HiringOutlook = Literal["Favourable", "Competitive", "Hard to fill"]
WorkMode = Literal["remote", "hybrid", "on-site"]

_WORK_MODES = {
    "remote": "remote",
    "hybrid": "hybrid",
    "on-site": "on-site",
    "onsite": "on-site",
    "on site": "on-site",
}


class HiringRequest(BaseModel):
    """What the user submitted before the graph changes any working fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: str = Field(min_length=1)
    location: str = Field(min_length=1)
    experience_level: str | None = None
    work_mode: WorkMode | None = None
    currency: str | None = None
    raw_text: str | None = None

    @field_validator("experience_level", "currency", "raw_text", mode="before")
    @classmethod
    def blank_is_missing(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("work_mode", mode="before")
    @classmethod
    def normalize_work_mode(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            if not value.strip():
                return None
            normalized = _WORK_MODES.get(value.strip().lower())
            if normalized is None:
                allowed = "remote, hybrid, on-site"
                raise ValueError(f"work_mode must be one of: {allowed}.")
            return normalized
        return value

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip().upper()


class SearchPlan(BaseModel):
    """The Adzuna query the fetch step is allowed to run."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    titles: list[str] = Field(min_length=1)
    country: str = Field(min_length=2, max_length=2)
    where: str = Field(min_length=1)
    max_days_old: int = Field(ge=1)
    target_count: int = Field(ge=1)
    query: str = Field(min_length=1)
    query_or: str | None = None

    @field_validator("country")
    @classmethod
    def lowercase_country(cls, value: str) -> str:
        normalized = value.lower()
        supported = {
            "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
            "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
        }
        if normalized not in supported:
            raise ValueError("country must be an Adzuna-supported country code")
        return normalized

    @field_validator("titles")
    @classmethod
    def titles_are_nonempty(cls, value: list[str]) -> list[str]:
        cleaned = [title.strip() for title in value if title and title.strip()]
        if not cleaned:
            raise ValueError("titles must include at least one title.")
        return cleaned


class JobPosting(BaseModel):
    """One deduped Adzuna posting.

    Salary fields are null when the source omitted pay or sent a non-positive
    number. Null means undisclosed. It is not a salary of zero.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str | None = None
    location: str | None = None
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    contract_time: str | None = None
    url: str | None = None
    description_snippet: str = ""
    country: str = Field(min_length=2, max_length=2)

    @field_validator(
        "company",
        "location",
        "created",
        "contract_time",
        mode="before",
    )
    @classmethod
    def blank_text_is_missing(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("salary_min", "salary_max", mode="before")
    @classmethod
    def non_positive_salary_is_missing(cls, value: object) -> float | None:
        if value is None or value == "":
            return None
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("salary values must be numeric when present.") from exc
        if number <= 0:
            return None
        return number

    @field_validator("country")
    @classmethod
    def lowercase_country(cls, value: str) -> str:
        return value.lower()


class RetryCounter(BaseModel):
    """Independent retry budgets and the request totals beside them.

    search_broaden, adzuna_retries, and llm_retries do not reset each other.
    """

    model_config = ConfigDict(extra="forbid")

    search_broaden: int = Field(default=0, ge=0)
    adzuna_retries: int = Field(default=0, ge=0)
    llm_retries: int = Field(default=0, ge=0)
    adzuna_requests: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    batches: int = Field(default=0, ge=0)


class RunError(BaseModel):
    """A failure the run survived, or the failure that stopped a stage."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    stage: str = Field(min_length=1)
    message: str = Field(min_length=1)
    recoverable: bool = False


class EmployerCount(BaseModel):
    """How many relevant postings name one employer."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    posting_count: int = Field(ge=1)
    posting_ids: list[str] = Field(default_factory=list)


class DemandStats(BaseModel):
    """Volume computed from the deduped postings.

    recent_postings is null when no posting has a parseable created date.
    That is different from a recent count of zero.
    """

    model_config = ConfigDict(extra="forbid")

    relevant_postings: int = Field(ge=0)
    named_employer_count: int = Field(default=0, ge=0)
    dated_postings: int = Field(ge=0)
    recent_postings: int | None = Field(default=None, ge=0)
    recent_window_days: int = Field(default=14, ge=1)
    top_employers: list[EmployerCount] = Field(default_factory=list)
    date_distribution: list["PostingDateCount"] = Field(default_factory=list)
    recent_posting_ids: list[str] = Field(default_factory=list)


class PostingDateCount(BaseModel):
    """Count of dated postings in one calendar month."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    month: str = Field(min_length=7, max_length=7)
    posting_count: int = Field(ge=1)
    posting_ids: list[str] = Field(default_factory=list)


class CompensationGroup(BaseModel):
    """Annualized compensation statistics for exactly one currency."""

    model_config = ConfigDict(extra="forbid")

    currency: str | None
    period: Literal["annual"] = "annual"
    disclosed_count: int = Field(ge=0)
    usable_count: int = Field(ge=0)
    disclosure_share: float | None = Field(default=None, ge=0, le=1)
    median_annual: float | None = Field(default=None, gt=0)
    p25_annual: float | None = Field(default=None, gt=0)
    p75_annual: float | None = Field(default=None, gt=0)
    excluded_unusable_count: int = Field(default=0, ge=0)
    posting_ids: list[str] = Field(default_factory=list)
    disclosed_posting_ids: list[str] = Field(default_factory=list)


class CompensationStats(BaseModel):
    """Annual pay in one currency, computed only from usable disclosures.

    Percentiles and disclosure_share are null when they cannot be computed.
    They are not stored as zero.
    """

    model_config = ConfigDict(extra="forbid")

    currency: str | None = None
    period: Literal["annual"] = "annual"
    disclosed_count: int = Field(default=0, ge=0)
    usable_count: int = Field(default=0, ge=0)
    disclosure_share: float | None = Field(default=None, ge=0, le=1)
    median_annual: float | None = Field(default=None, gt=0)
    p25_annual: float | None = Field(default=None, gt=0)
    p75_annual: float | None = Field(default=None, gt=0)
    excluded_unusable_count: int = Field(default=0, ge=0)
    groups: list[CompensationGroup] = Field(default_factory=list)


class SkillStat(BaseModel):
    """A skill counted once per posting after alias merge."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    skill: str = Field(min_length=1)
    posting_count: int = Field(ge=1)
    percentage: float = Field(ge=0, le=100)
    posting_ids: list[str] = Field(default_factory=list)


class MarketAnalysis(BaseModel):
    """Stats for the full deduped set. Batch merges must not replace this."""

    model_config = ConfigDict(extra="forbid")

    demand: DemandStats
    compensation: CompensationStats
    skills: list[SkillStat] = Field(default_factory=list)
    posting_ids: list[str] = Field(default_factory=list)
    skills_complete: bool = True
    failed_skill_batches: list[int] = Field(default_factory=list)
    batch_count: int = Field(default=0, ge=0)


class Insight(BaseModel):
    """One finding, the confidence band, and how many postings support it."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    finding: str = Field(min_length=1)
    confidence: Confidence
    posting_count: int = Field(ge=0)
    justification: str = Field(min_length=1)
    posting_ids: list[str] = Field(default_factory=list)


class Recommendations(BaseModel):
    """Title, pay band, and skills to lead the job description with.

    salary_band is null when usable salary data was not available.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    job_title: str = Field(min_length=1)
    salary_band: str | None = None
    top_skills: list[str] = Field(default_factory=list)

    @field_validator("salary_band", mode="before")
    @classmethod
    def blank_band_is_missing(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class RunNotes(BaseModel):
    """Trace of the run: questions, counts, assumptions, and limit stops."""

    model_config = ConfigDict(extra="forbid")

    questions: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    postings_fetched: int = Field(default=0, ge=0)
    postings_analysed: int = Field(default=0, ge=0)
    broaden_attempts: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    adzuna_requests: int = Field(default=0, ge=0)
    adzuna_retries: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    llm_retries: int = Field(default=0, ge=0)
    batch_count: int = Field(default=0, ge=0)
    skill_analysis_complete: bool = True
    limits_reached: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """The client-facing brief. Markdown is rendered from this object later."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    summary: str = Field(min_length=1)
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    outlook_reason: str = Field(min_length=1)
    run_notes: RunNotes
