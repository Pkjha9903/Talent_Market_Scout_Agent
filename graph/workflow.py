"""LangGraph workflow with checkpointed clarification and Adzuna search."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, field_validator

from graph.state import TalentScoutState, initial_state
from models import (
    HiringRequest,
    JobPosting,
    MarketAnalysis,
    MarketBrief,
    RetryCounter,
    RunError,
    RunNotes,
    SearchPlan,
)
from tools.jobs_api import fetch_job_postings, run_tool_calls, search_adzuna_jobs
from services.job_processor import process_postings, title_variations
from services.market_analyzer import analyze_market as calculate_market_analysis
from services.report_generation import create_market_brief, render_report_markdown, report_json as serialize_report

MIN_POSTINGS = 15
MAX_BROADEN_RETRIES = 2
KNOWN_CITIES = {
    "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "chennai",
    "pune", "london", "singapore", "new york", "san francisco",
}
INDIA_LOCATION_HINTS = (
    "india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad",
    "chennai", "pune",
)


class BroadeningProposal(BaseModel):
    """LLM proposal for a bounded, semantically broader search."""

    model_config = ConfigDict(extra="forbid")

    title_variants: list[str] = Field(min_length=1, max_length=5)
    max_days_old: int = Field(ge=1, le=90)
    rationale: str = Field(min_length=1, max_length=240)

    @field_validator("title_variants")
    @classmethod
    def clean_variants(cls, values: list[str]) -> list[str]:
        cleaned = list(dict.fromkeys(value.strip() for value in values if value.strip()))
        if not cleaned:
            raise ValueError("at least one non-empty title variant is required")
        return cleaned


def intake_request(state: TalentScoutState) -> dict[str, Any]:
    """Normalize an initial request into the typed state used by the graph."""
    request = state.get("request")
    if request is None:
        request = HiringRequest(
            role=state.get("role", ""),
            location=state.get("location", ""),
            experience_level=state.get("experience_level"),
            work_mode=state.get("work_mode"),
            currency=state.get("currency"),
            raw_text=state.get("raw_request"),
        )
    return {
        "request": request,
        "raw_request": request.raw_text or state.get("raw_request", ""),
        "backend_logs": [_event("Intake", f"Request received for {request.role} in {request.location}.")],
    }


def validate_request(state: TalentScoutState) -> dict[str, Any]:
    """Mark specific role and city requests clear; vague inputs are clarified."""
    role = state["role"].strip()
    location = state["location"].strip()
    role_is_specific = len(role.split()) >= 2
    location_is_specific = _location_is_specific(location)
    clear = role_is_specific and location_is_specific
    return {
        "request_clear": clear,
        "backend_logs": [_event("Validation", "Request is sufficiently specific." if clear else "Request needs clarification.")],
    }


def _questions_for(state: TalentScoutState) -> list[str]:
    questions: list[str] = []
    role = state["role"].strip()
    location = state["location"].strip()
    if len(role.split()) < 2:
        questions.append(
            f"What kind of {role or 'role'} do you mean (for example, backend, frontend, or data engineer)?"
        )
    if not _location_is_specific(location):
        questions.append(
            f"Which city or metro area in {location} should I use for the talent search?"
        )
    if not state.get("experience_level"):
        questions.append("What experience level should I target?")
    return questions[:3]


def clarify_request(state: TalentScoutState) -> dict[str, Any]:
    """Pause for targeted user answers and apply them after resume."""
    questions = state.get("clarification_questions") or _questions_for(state)
    answers_payload = interrupt({
        "type": "clarification",
        "questions": questions,
        "request": state["raw_request"],
        "instructions": "Resume with {'answers': ['answer 1', ...]} or a list of answers.",
    })
    if isinstance(answers_payload, dict):
        answers = answers_payload.get("answers", [])
    else:
        answers = answers_payload
    if isinstance(answers, str):
        answers = [answers]
    if not isinstance(answers, list):
        answers = []
    cleaned_answers = [str(answer).strip() for answer in answers if str(answer).strip()]
    assumptions = [f"Clarification: {q} Answer: {a}" for q, a in zip(questions, cleaned_answers)]
    update: dict[str, Any] = {
        "clarification_questions": questions,
        "clarification_answers": cleaned_answers,
        "assumptions": assumptions,
        "request_clear": True,
        "backend_logs": [_event("Clarification", f"Accepted {len(cleaned_answers)} answer(s); continuing this thread.")],
    }
    for question, answer in zip(questions, cleaned_answers):
        lowered = question.lower()
        if "what kind of" in lowered:
            update["role"] = answer
        elif "which city" in lowered:
            parent_region = state["location"].strip()
            update["location"] = answer if parent_region.lower() in answer.lower() else f"{answer}, {parent_region}"
        elif "experience level" in lowered:
            update["experience_level"] = answer
    return update


def plan_search(state: TalentScoutState) -> dict[str, Any]:
    """Create a modest, typed search plan from the clarified request."""
    location = state["location"]
    country = _country_for_location(location)
    query = state["role"]
    plan = SearchPlan(
        country=country,
        where=location,
        max_days_old=30,
        target_count=state.get("search_target_postings", 25),
        query=query,
    )
    return {
        "search_plan": plan,
        "backend_logs": [_event("Search plan", f"title={plan.query}; location={plan.where}; country={plan.country}; target={plan.target_count}; recency_days={plan.max_days_old}")],
    }


def approve_search_plan(state: TalentScoutState) -> dict[str, Any]:
    """Pause before the first API request so the user can approve or edit the plan."""
    plan = state["search_plan"]
    request = state["request"]
    decision = interrupt({
        "type": "search_plan_approval",
        "plan": plan.model_dump(mode="json"),
        "request": {
            "role": state["role"],
            "location": state["location"],
            "experience_level": state.get("experience_level") or "",
            "work_mode": state.get("work_mode") or "",
            "currency": state.get("currency") or "",
        },
        "instructions": "Resume with {'action': 'approve'} or {'action': 'edit', ...}.",
    })
    if not isinstance(decision, dict):
        raise ValueError("Search plan response must be an approval or edit object.")
    if decision.get("action") == "approve":
        return {"backend_logs": [_event("Plan approval", "User approved the search plan; fetching can begin.")]}
    if decision.get("action") != "edit":
        raise ValueError("Search plan action must be 'approve' or 'edit'.")

    role = str(decision.get("role", state["role"])).strip()
    location = str(decision.get("location", state["location"])).strip()
    experience = str(decision.get("experience_level", state.get("experience_level") or "")).strip() or None
    work_mode = str(decision.get("work_mode", state.get("work_mode") or "")).strip().lower() or None
    currency = str(decision.get("currency", state.get("currency") or "")).strip() or None
    if not role or not location:
        raise ValueError("Role and location are required to edit the search plan.")

    titles_value = decision.get("titles", [plan.query, *(plan.query_or.split(" | ") if plan.query_or else [])])
    if isinstance(titles_value, str):
        titles = [part.strip() for part in titles_value.split(",") if part.strip()]
    elif isinstance(titles_value, list):
        titles = [str(part).strip() for part in titles_value if str(part).strip()]
    else:
        titles = []
    old_titles = [plan.query, *(plan.query_or.split(" | ") if plan.query_or else [])]
    if role != state["role"] and titles == old_titles:
        titles = [role]
    if not titles:
        titles = [role]
    max_days_old = int(decision.get("max_days_old", plan.max_days_old))
    target_count = int(decision.get("target_count", plan.target_count))
    max_postings = state.get("max_postings", 250)
    target_count = min(max(1, target_count), max_postings)
    updated_plan = SearchPlan(
        country=str(decision.get("country") or _country_for_location(location)),
        where=location,
        max_days_old=max_days_old,
        target_count=target_count,
        query=titles[0],
        query_or=" | ".join(dict.fromkeys(titles[1:])) or None,
    )
    updated_request = HiringRequest.model_validate({
        **request.model_dump(),
        "role": role,
        "location": location,
        "experience_level": experience,
        "work_mode": work_mode,
        "currency": currency,
    })
    changes = [
        f"role={role}", f"location={location}", f"titles={', '.join(titles)}",
        f"recency_days={max_days_old}", f"target={target_count}",
    ]
    return {
        "request": updated_request,
        "role": role,
        "location": location,
        "experience_level": experience,
        "work_mode": work_mode,
        "currency": currency,
        "search_plan": updated_plan,
        "search_target_postings": target_count,
        "search_min_postings": min(state.get("search_min_postings", target_count), target_count),
        "assumptions": ["User edited the search plan before any Adzuna fetch."],
        "backend_logs": [_event("Plan approval", "User edited the search plan; " + "; ".join(changes))],
    }


def fetch_jobs(
    state: TalentScoutState,
    *,
    job_search_llm: Any = None,
    jobs_fetcher: Callable[..., list[JobPosting]] | None = None,
) -> dict[str, Any]:
    """Fetch real postings, optionally letting the bound LLM choose tool use.

    Inject ``job_search_llm`` to use Gemini function calling. When omitted,
    known and validated plan fields are passed directly to the API tool.
    """
    plan = state["search_plan"]
    if not plan.query.strip() or not plan.where.strip() or len(plan.country) != 2:
        return {"job_postings": [], "broaden_pending": False}
    previous = state.get("job_postings", [])
    target_count = state.get("search_target_postings", plan.target_count)
    remaining_count = max(1, target_count - len(previous))
    active_plan = plan.model_copy(update={"target_count": remaining_count})
    signature = hashlib.sha256(
        f"{plan.country}|{plan.query}|{plan.query_or or ''}|{plan.where}|{plan.max_days_old}".lower().encode()
    ).hexdigest()
    history = state.get("search_history", [])
    if signature in history:
        return {
            "broaden_pending": False,
            "backend_logs": [_event("Search", "Skipped a repeated search signature.")],
        }
    errors: list[RunError] = []
    events: list[dict[str, str]] = [_event(
        "Adzuna request",
        f"title={plan.query}; location={plan.where}; country={plan.country}; target={remaining_count}; date_limit_days={plan.max_days_old}; title_variants={plan.query_or or 'none'}",
    )]
    if job_search_llm is not None:
        retry_number = state["retry_counter"].search_broaden
        broadened = retry_number > 0
        prompt = (
            "Search for relevant job postings using the available search_adzuna_jobs tool. "
            "Call the tool once with the supplied search arguments; keep the location and country unchanged. "
            f"Original role: {state['role']}; Location: {plan.where}; Country: {plan.country}. "
            f"Search title: {plan.query}; additional title variants: {plan.query_or or 'none'}. "
            f"Include postings from the last {plan.max_days_old} days and request at most {remaining_count} additional relevant postings. "
            + (f"This is broadening retry {retry_number}/{state.get('search_max_retries', MAX_BROADEN_RETRIES)}; use the broadened variants and date window. " if broadened else "")
        )
        try:
            llm_events: list[dict[str, str]] = []
            variants = [item.strip() for item in (plan.query_or or "").split("|") if item.strip()]
            fetched = run_tool_calls(
                job_search_llm, prompt, target_count=remaining_count,
                event_callback=llm_events.append,
                argument_overrides={
                    "title": plan.query,
                    "location": plan.where,
                    "country": plan.country,
                    "max_days_old": plan.max_days_old,
                    "title_variants": variants,
                    "target_count": remaining_count,
                },
            )
            events.extend(llm_events)
            if broadened and not any(event.get("stage") == "Adzuna tool response" for event in llm_events):
                events.append(_event("Tool fallback", "Gemini did not execute a valid tool call; invoking the same Adzuna tool with the validated broadened plan."))
                raw_results = search_adzuna_jobs.invoke({
                    "title": plan.query,
                    "location": plan.where,
                    "country": plan.country,
                    "max_days_old": plan.max_days_old,
                    "title_variants": variants,
                    "target_count": remaining_count,
                })
                fetched = [JobPosting.model_validate(item) for item in raw_results]
        except Exception as exc:
            fetched = []
            errors.append(RunError(stage="fetch_jobs", message=f"Adzuna tool call failed ({type(exc).__name__})."))
            events.append(_event("Tool error", f"Adzuna tool call failed ({type(exc).__name__})."))
    else:
        try:
            fetched = (jobs_fetcher or fetch_job_postings)(active_plan)
        except Exception as exc:
            fetched = []
            errors.append(RunError(stage="fetch_jobs", message=f"Adzuna fetch failed ({type(exc).__name__})."))
            events.append(_event("Adzuna error", f"Adzuna fetch failed ({type(exc).__name__}); no postings were added."))
    sample = [_posting_log_summary(posting) for posting in fetched[:10]]
    events.append(_event(
        "Adzuna response",
        json.dumps({"fetched_count": len(fetched), "sample": sample}, ensure_ascii=False),
    ))
    max_postings = state.get("max_postings", 250)
    processed = process_postings(
        [*previous, *fetched],
        role=state["role"],
        location=state["location"],
        country=plan.country,
        max_postings=max_postings,
    )
    retry_counter = state["retry_counter"].model_copy(update={
        "llm_calls": state["retry_counter"].llm_calls + (1 if job_search_llm is not None else 0),
    })
    return {
        "job_postings": processed,
        "retry_counter": retry_counter,
        "fetched_postings_count": state.get("fetched_postings_count", 0) + len(fetched),
        "search_history": [*history, signature],
        "broaden_pending": False,
        "errors": errors,
        "backend_logs": events,
    }


def check_postings(state: TalentScoutState) -> dict[str, Any]:
    """Check unique relevant evidence; API failures stop search broadening."""
    minimum = state.get("search_min_postings", MIN_POSTINGS)
    enough = len(state.get("job_postings", [])) >= minimum
    counter = state["retry_counter"]
    failed = any(error.stage == "fetch_jobs" for error in state.get("errors", []))
    broaden_pending = not enough and counter.search_broaden < state.get("search_max_retries", MAX_BROADEN_RETRIES) and not failed
    return {
        "enough_postings": enough,
        "insufficient_data": not enough,
        "broaden_pending": broaden_pending,
        "backend_logs": [_event(
            "Posting check",
            f"relevant_unique={len(state.get('job_postings', []))}; minimum={minimum}; broaden_pending={broaden_pending}; retries_used={counter.search_broaden}",
        )],
    }


def broaden_search(
    state: TalentScoutState,
    *,
    broadening_llm: Any = None,
) -> dict[str, Any]:
    """Ask the LLM for broader title variants, with bounded deterministic fallback."""
    retry_number = state["retry_counter"].search_broaden + 1
    current_plan = state["search_plan"]
    previous_variants = [item.strip() for item in (current_plan.query_or or "").split("|") if item.strip()]
    minimum_days = min(max(current_plan.max_days_old + 1, 30 * (retry_number + 1)), 90)
    rationale = ""
    errors: list[RunError] = []

    if broadening_llm is not None:
        prompt = (
            "Broaden this job search because the current query returned too few relevant, unique postings. "
            "Suggest up to five concise alternative job-title phrases that still match the same role, "
            "including common synonyms and title variants. Do not change the location or country. "
            f"Role: {state['role']}; location: {current_plan.where}; country: {current_plan.country}. "
            f"Original title query: {current_plan.query}. Previously tried variants: {previous_variants or 'none'}. "
            f"Search recency must expand to at least {minimum_days} days and no more than 90 days. "
            "Return only the requested structured proposal, including a brief rationale."
        )
        try:
            structured = broadening_llm.with_structured_output(BroadeningProposal)
            raw_proposal = structured.invoke(prompt)
            proposal = raw_proposal if isinstance(raw_proposal, BroadeningProposal) else BroadeningProposal.model_validate(raw_proposal)
            candidates = [
                item for item in proposal.title_variants
                if item.casefold() != current_plan.query.casefold()
            ]
            if not candidates:
                raise ValueError("LLM proposal contained no alternative title variants")
            variants = list(dict.fromkeys([*previous_variants, *candidates]))[:5]
            max_days_old = max(minimum_days, min(90, proposal.max_days_old))
            rationale = proposal.rationale
        except Exception as exc:
            variants = _fallback_broadening_variants(state["role"], previous_variants)
            max_days_old = minimum_days
            rationale = f"LLM broadening proposal failed ({type(exc).__name__}); deterministic fallback used."
            errors.append(RunError(
                stage="broaden_search",
                message=rationale,
                recoverable=True,
            ))
    else:
        variants = _fallback_broadening_variants(state["role"], previous_variants)
        max_days_old = minimum_days
        rationale = "No broadening LLM supplied; deterministic title variants used."

    plan = current_plan.model_copy(update={
        "query_or": " | ".join(variants) if variants else current_plan.query,
        "max_days_old": max_days_old,
    })
    counter = state["retry_counter"].model_copy(update={"search_broaden": retry_number})
    if broadening_llm is not None:
        counter = counter.model_copy(update={"llm_calls": counter.llm_calls + 1})
    result: dict[str, Any] = {
        "search_plan": plan,
        "retry_counter": counter,
        "backend_logs": [_event(
            "LLM search broadening" if broadening_llm is not None and not errors else "Search broadening",
            f"Attempt {retry_number}/{state.get('search_max_retries', MAX_BROADEN_RETRIES)}; title_variants={plan.query_or}; recency_days={plan.max_days_old}; rationale={rationale}",
        )],
    }
    if errors:
        result["errors"] = errors
    return result


def _fallback_broadening_variants(role: str, previous: list[str]) -> list[str]:
    prior = {item.casefold() for item in previous}
    prior.add(role.casefold())
    variants = [item for item in title_variations(role) if item.casefold() not in prior]
    if not variants:
        variants = previous or [role]
    return list(dict.fromkeys(variants))[:5]


def analyze_market(
    state: TalentScoutState,
    *,
    skill_llm: Any = None,
    skill_extractor: Callable[..., Any] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run deterministic market calculations and batched skill extraction."""
    analysis, metrics = calculate_market_analysis(
        state.get("job_postings", []),
        skill_llm=skill_llm,
        skill_extractor=skill_extractor,
        progress_callback=progress_callback,
    )
    count = len(state.get("job_postings", []))
    limits = list(state.get("run_notes", RunNotes()).limits_reached)
    if state.get("insufficient_data"):
        limits.append(
            f"Insufficient relevant postings: {count} found, {state.get('search_min_postings', MIN_POSTINGS)} required, after {state['retry_counter'].search_broaden} broadening retries."
        )
    notes = RunNotes(
        questions=state.get("clarification_questions", []),
        answers=state.get("clarification_answers", []),
        postings_fetched=state.get("fetched_postings_count", count),
        postings_analysed=count,
        broaden_attempts=state["retry_counter"].search_broaden,
        assumptions=[
            *state.get("assumptions", []),
            "Salary range endpoints are represented by their midpoint before annualization.",
            "Annualization uses 2,080 hours, 260 days, 52 weeks, or 12 months per year.",
            "Salary groups are never combined across currencies; no exchange-rate conversion is applied.",
            "Adzuna supplies local-currency salary values but often omits pay period; unknown periods are excluded from annualized statistics.",
            "Confidence bands: Low <8 postings, Medium 8-19, High >=20.",
        ],
        errors=[error.message for error in state.get("errors", [])] + metrics["errors"],
        adzuna_requests=state["retry_counter"].adzuna_requests,
        adzuna_retries=state["retry_counter"].adzuna_retries,
        llm_calls=state["retry_counter"].llm_calls + metrics["llm_calls"],
        llm_retries=state["retry_counter"].llm_retries + metrics["llm_retries"],
        batch_count=metrics["batch_count"],
        skill_analysis_complete=metrics["skill_analysis_complete"],
        limits_reached=limits,
    )
    analysis_errors = [
        RunError(stage="analyze_market", message=message, recoverable=True)
        for message in metrics["errors"]
    ]
    retry_counter = state["retry_counter"].model_copy(update={
        "llm_calls": state["retry_counter"].llm_calls + metrics["llm_calls"],
        "llm_retries": state["retry_counter"].llm_retries + metrics["llm_retries"],
        "batches": state["retry_counter"].batches + metrics["batch_count"],
    })
    return {
        "analysis": analysis,
        "run_notes": notes,
        "retry_counter": retry_counter,
        "errors": analysis_errors,
        "backend_logs": [_event(
            "Market analysis",
            f"postings={count}; skill_batches={metrics['batch_count']}; skill_analysis_complete={metrics['skill_analysis_complete']}; llm_calls={metrics['llm_calls']}",
        )],
    }


def generate_report(
    state: TalentScoutState,
    *,
    narrative_llm: Any = None,
) -> dict[str, Any]:
    """Generate validated JSON and readable Markdown from the analysis."""
    report = create_market_brief(
        state["analysis"],
        role=state["role"],
        location=state["location"],
        run_notes=state.get("run_notes", RunNotes()),
        preferred_currency=state.get("currency"),
        narrative_llm=narrative_llm,
    )
    json_output = serialize_report(report)
    markdown_output = render_report_markdown(report)
    return {
        "report": report,
        "run_notes": report.run_notes,
        "report_json": json_output,
        "report_markdown": markdown_output,
        "backend_logs": [_event("Report", "Validated JSON and Markdown reports generated.")],
    }


def _route_after_validation(state: TalentScoutState) -> str:
    return "plan_search" if state["request_clear"] else "clarify_request"


def _route_after_clarification(_: TalentScoutState) -> str:
    return "plan_search"


def _location_is_specific(location: str) -> bool:
    normalized = location.strip().casefold()
    return "," in normalized or normalized in KNOWN_CITIES


def _country_for_location(location: str) -> str:
    return "in" if any(hint in location.lower() for hint in INDIA_LOCATION_HINTS) else "us"


def _route_after_check(state: TalentScoutState) -> str:
    if state["enough_postings"]:
        return "analyze_market"
    if state.get("broaden_pending", False):
        return "broaden_search"
    return "analyze_market"


def _event(stage: str, message: str) -> dict[str, str]:
    return {"stage": stage, "message": message}


def _posting_log_summary(posting: JobPosting) -> dict[str, Any]:
    """Keep useful tool output visible without dumping full descriptions."""
    return {
        "id": posting.id,
        "title": posting.title,
        "company": posting.company,
        "location": posting.location,
        "salary_min": posting.salary_min,
        "salary_max": posting.salary_max,
        "salary_currency": posting.salary_currency,
        "url": posting.url,
    }


def build_graph(
    *,
    checkpointer: MemorySaver | None = None,
    job_search_llm: Any = None,
    broadening_llm: Any = None,
    jobs_fetcher: Callable[..., list[JobPosting]] | None = None,
    skill_llm: Any = None,
    skill_extractor: Callable[..., Any] | None = None,
    narrative_llm: Any = None,
):
    """Build and compile the checkpointed Talent Market Scout StateGraph."""
    builder = StateGraph(TalentScoutState)
    builder.add_node("intake_request", intake_request)
    builder.add_node("validate_request", validate_request)
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_search_plan", approve_search_plan)
    def fetch_node(state: TalentScoutState) -> dict[str, Any]:
        llm = job_search_llm or broadening_llm
        if llm is None and jobs_fetcher is None:
            from llm_pick import get_low_level_llm

            llm = get_low_level_llm()
        return fetch_jobs(state, job_search_llm=llm, jobs_fetcher=jobs_fetcher)

    def broaden_node(state: TalentScoutState) -> dict[str, Any]:
        llm = broadening_llm or job_search_llm
        if llm is None and jobs_fetcher is None:
            from llm_pick import get_low_level_llm

            llm = get_low_level_llm()
        return broaden_search(state, broadening_llm=llm)

    builder.add_node("fetch_jobs", fetch_node)
    builder.add_node("check_postings", check_postings)
    builder.add_node("broaden_search", broaden_node)
    def analyze_node(state: TalentScoutState) -> dict[str, Any]:
        llm = skill_llm if skill_llm is not None else narrative_llm
        if llm is None and skill_extractor is None:
            try:
                from llm_pick import get_medium_level_llm

                llm = get_medium_level_llm()
            except (ValueError, ImportError):
                llm = None
        try:
            from langgraph.config import get_stream_writer

            writer = get_stream_writer()
            progress = lambda done, total: writer({
                "stage": "Skill extraction",
                "message": f"Analyzed skill batch {done} of {total}…",
            })
        except (ImportError, RuntimeError):
            progress = None
        return analyze_market(
            state, skill_llm=llm, skill_extractor=skill_extractor,
            progress_callback=progress,
        )

    def report_node(state: TalentScoutState) -> dict[str, Any]:
        llm = narrative_llm if narrative_llm is not None else skill_llm
        return generate_report(state, narrative_llm=llm)

    builder.add_node("analyze_market", analyze_node)
    builder.add_node("generate_report", report_node)

    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "validate_request")
    builder.add_conditional_edges("validate_request", _route_after_validation)
    builder.add_conditional_edges("clarify_request", _route_after_clarification)
    builder.add_edge("plan_search", "approve_search_plan")
    builder.add_edge("approve_search_plan", "fetch_jobs")
    builder.add_edge("fetch_jobs", "check_postings")
    builder.add_conditional_edges("check_postings", _route_after_check)
    builder.add_edge("broaden_search", "fetch_jobs")
    builder.add_edge("analyze_market", "generate_report")
    builder.add_edge("generate_report", END)

    trusted_models = [
        ("models", name)
        for name in (
            "HiringRequest", "RetryCounter", "JobPosting", "SearchPlan",
            "MarketAnalysis", "MarketBrief", "RunNotes", "DemandStats",
            "CompensationStats", "CompensationGroup", "PostingDateCount",
            "Insight", "Recommendations", "EmployerCount", "SkillStat",
            "RunError",
        )
    ]
    saver = checkpointer or MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=trusted_models)
    )
    return builder.compile(checkpointer=saver)


def new_request_state(request: HiringRequest) -> TalentScoutState:
    """Convenience input constructor for command-line use and examples."""
    load_dotenv(override=False)
    state = initial_state(request)
    state["max_postings"] = _bounded_int("ADZUNA_MAX_POSTINGS", 250, 1, 500)
    target = _bounded_int("SEARCH_TARGET_POSTINGS", 25, 1, state["max_postings"])
    state["search_target_postings"] = target
    state["search_min_postings"] = min(
        target, _bounded_int("SEARCH_MIN_POSTINGS", MIN_POSTINGS, 1, 500)
    )
    state["search_max_retries"] = _bounded_int("SEARCH_BROADEN_MAX", MAX_BROADEN_RETRIES, 0, 2)
    state["fetched_postings_count"] = 0
    state["search_history"] = []
    return state


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return min(maximum, max(minimum, value))


__all__ = [
    "Command", "MemorySaver", "analyze_market", "approve_search_plan", "build_graph", "check_postings",
    "clarify_request", "fetch_jobs", "generate_report", "intake_request",
    "broaden_search", "new_request_state", "plan_search", "validate_request",
]
