"""Typed state for the Talent Market Scout StateGraph.

Later phases compile this TypedDict into a StateGraph. Nodes should return
a partial dict. `assumptions` and `errors` append: return only the new items.
Every other field is replaced by the value the node returns.

`request_clear` and `enough_postings` stay unset until those decisions run.
Missing means the decision has not happened. False means it has, and the
answer was no.
"""

from __future__ import annotations

import operator
from typing import Annotated, NotRequired, TypedDict

from models import (
    HiringRequest,
    JobPosting,
    MarketAnalysis,
    MarketBrief,
    RetryCounter,
    RunError,
    RunNotes,
    SearchPlan,
    WorkMode,
)


class TalentScoutState(TypedDict):
    """All data one run needs, from the hiring request through the brief."""

    raw_request: str
    request: NotRequired[HiringRequest]
    role: str
    location: str
    experience_level: NotRequired[str | None]
    work_mode: NotRequired[WorkMode | None]
    currency: NotRequired[str | None]

    request_clear: NotRequired[bool]
    clarification_questions: list[str]
    clarification_answers: list[str]
    assumptions: Annotated[list[str], operator.add]
    backend_logs: Annotated[list[dict[str, str]], operator.add]

    search_plan: NotRequired[SearchPlan]
    job_postings: list[JobPosting]
    fetched_postings_count: NotRequired[int]
    search_history: NotRequired[list[str]]
    insufficient_data: NotRequired[bool]
    search_min_postings: NotRequired[int]
    search_target_postings: NotRequired[int]
    search_max_retries: NotRequired[int]
    max_postings: NotRequired[int]
    enough_postings: NotRequired[bool]
    broaden_pending: NotRequired[bool]

    retry_counter: RetryCounter
    analysis: NotRequired[MarketAnalysis]
    report: NotRequired[MarketBrief]
    report_json: NotRequired[str]
    report_markdown: NotRequired[str]
    run_notes: NotRequired[RunNotes]
    errors: Annotated[list[RunError], operator.add]


def initial_state(request: HiringRequest) -> TalentScoutState:
    """Copy a validated request into the fields the graph starts with.

    The raw request is kept unchanged. Working fields (`role`, `location`,
    and the optional filters) can be refined after clarification.
    """
    raw_request = request.raw_text or _default_raw_request(request)
    state: TalentScoutState = {
        "raw_request": raw_request,
        "request": request,
        "role": request.role,
        "location": request.location,
        "clarification_questions": [],
        "clarification_answers": [],
        "assumptions": [],
        "backend_logs": [],
        "job_postings": [],
        "retry_counter": RetryCounter(),
        "errors": [],
    }
    if request.experience_level is not None:
        state["experience_level"] = request.experience_level
    if request.work_mode is not None:
        state["work_mode"] = request.work_mode
    if request.currency is not None:
        state["currency"] = request.currency
    return state


def _default_raw_request(request: HiringRequest) -> str:
    parts = [request.role, request.location]
    if request.experience_level:
        parts.append(request.experience_level)
    if request.work_mode:
        parts.append(request.work_mode)
    if request.currency:
        parts.append(request.currency)
    return ", ".join(parts)
