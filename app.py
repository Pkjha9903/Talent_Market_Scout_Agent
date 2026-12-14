"""Streamlit interface for the Talent Market Scout Agent."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from graph.workflow import build_graph, new_request_state
from models import HiringRequest

logger = logging.getLogger(__name__)

@st.cache_resource(show_spinner=False)
def get_graph():
    """Keep one compiled graph/checkpointer per Streamlit server process."""
    return build_graph()


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _append_chat_message(role: str, content: str) -> None:
    messages = st.session_state.setdefault("scout_chat_messages", [])
    messages.append({"role": role, "content": content})


def _show_chat_history() -> None:
    for message in st.session_state.get("scout_chat_messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def _start_new_conversation() -> None:
    st.session_state.scout_pending_thread = None
    st.session_state.scout_pending_type = None
    st.session_state.scout_pending_plan = None
    st.session_state.scout_pending_questions = []
    st.session_state.scout_result = None
    st.session_state.scout_error = None
    st.session_state.scout_backend_logs = []
    st.session_state.scout_conversation_id = str(uuid.uuid4())
    st.session_state.scout_active_query = ""
    st.session_state.scout_chat_messages = []


def _parse_hiring_request(message: str) -> tuple[str, str] | None:
    """Accept 'Role, Location' or 'Role in Location' chat input."""
    text = message.strip()
    if "," in text:
        role, location = text.split(",", 1)
    else:
        match = re.search(r"\s+in\s+", text, flags=re.IGNORECASE)
        if not match:
            return None
        role, location = text[:match.start()], text[match.end():]
    role, location = role.strip(), location.strip()
    return (role, location) if role and location else None


def _save_recent_result(query: str, result: dict[str, Any]) -> None:
    recents = st.session_state.setdefault("scout_recent_runs", [])
    recents[:] = [item for item in recents if item["query"] != query]
    recents.insert(0, {"id": str(uuid.uuid4()), "query": query, "result": result})
    del recents[5:]


def _run_graph_with_progress(
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    status: Any,
) -> dict[str, Any]:
    """Stream completed graph stages into the active Streamlit status panel."""
    interrupts: tuple[Any, ...] = ()
    for mode, event in graph.stream(
        graph_input, config, stream_mode=["updates", "custom"]
    ):
        if mode == "custom":
            status.write(event.get("message", "Working…"))
            continue
        if "__interrupt__" in event:
            interrupts = event["__interrupt__"]
            payload = interrupts[0].value if interrupts else {}
            status.write(
                "Waiting for you to review the search plan."
                if payload.get("type") == "search_plan_approval"
                else "Waiting for your clarification."
            )
        elif "plan_search" in event:
            status.write("Search plan ready. Pausing for your approval before fetching...")
        elif "fetch_jobs" in event:
            status.write("Adzuna results received. Filtering and removing duplicates...")
        elif "check_postings" in event:
            decision = event["check_postings"]
            if decision.get("enough_postings"):
                status.write("Posting target met. Analyzing the market...")
            elif decision.get("broaden_pending"):
                status.write("Too few relevant postings. Broadening the search...")
            else:
                status.write("Analyzing the available postings...")
        elif "broaden_search" in event:
            status.write("Search broadened. Fetching additional postings...")
        elif "analyze_market" in event:
            status.write("Market analysis finished. Preparing the brief...")
        elif "generate_report" in event:
            status.write("JSON and Markdown reports generated.")

    result = dict(graph.get_state(config).values)
    if interrupts:
        result["__interrupt__"] = interrupts
    return result


def _accept_output(output: dict[str, Any], thread_id: str, query: str = "") -> None:
    if output.get("backend_logs") is not None:
        st.session_state.scout_backend_logs = output["backend_logs"]
    st.session_state.scout_error = None
    interrupts = output.get("__interrupt__") or []
    if interrupts:
        payload = interrupts[0].value
        st.session_state.scout_pending_thread = thread_id
        pending_type = payload.get("type", "clarification")
        st.session_state.scout_pending_type = pending_type
        st.session_state.scout_pending_plan = payload if pending_type == "search_plan_approval" else None
        st.session_state.scout_pending_questions = payload.get("questions", [])
        st.session_state.scout_result = None
        if pending_type == "search_plan_approval":
            plan = payload["plan"]
            question_text = (
                "The search plan is ready. Please review it below and approve it or make edits "
                "before I fetch postings.\n\n"
                f"**{plan['query']}** in **{plan['where']}** · last {plan['max_days_old']} days · "
                f"target {plan['target_count']} postings."
            )
        else:
            question_text = "I need a little more detail before searching:\n\n" + "\n".join(
                f"{index}. {question}"
                for index, question in enumerate(st.session_state.scout_pending_questions, start=1)
            )
        _append_chat_message("assistant", question_text)
        return

    st.session_state.scout_pending_thread = None
    st.session_state.scout_pending_type = None
    st.session_state.scout_pending_plan = None
    st.session_state.scout_pending_questions = []
    st.session_state.scout_result = output
    query = query or st.session_state.get("scout_active_query", "")
    report = output.get("report")
    if report is not None:
        _append_chat_message(
            "assistant",
            f"The market brief for **{report.recommendations.job_title}** is ready. Review the report below.",
        )
        if query:
            _save_recent_result(query, output)


def _show_backend_logs() -> None:
    """Show safe graph/tool events from the current or paused run."""
    logs = st.session_state.get("scout_backend_logs", [])
    with st.expander("Backend execution logs", expanded=False):
        if not logs:
            st.caption("Backend events will appear after the workflow starts.")
            return
        for event in logs:
            st.markdown(f"**{event.get('stage', 'Backend')}**")
            message = event.get("message", "")
            if event.get("stage") in {"Adzuna response", "Adzuna tool response", "Gemini tool call"}:
                st.code(message, language="json")
            else:
                st.write(message)


def _posting_salary(posting: Any) -> str | None:
    """Format the salary as supplied for one posting, without guessing its period."""
    low, high = posting.salary_min, posting.salary_max
    if low is None and high is None:
        return None
    currency = (posting.salary_currency or "").upper()
    prefix = f"{currency} " if currency else ""
    if low is not None and high is not None:
        amount = f"{low:,.0f}" if low == high else f"{low:,.0f}–{high:,.0f}"
    elif low is not None:
        amount = f"from {low:,.0f}"
    else:
        amount = f"up to {high:,.0f}"
    period_labels = {
        "annual": "per year", "yearly": "per year", "monthly": "per month",
        "weekly": "per week", "daily": "per day", "hourly": "per hour",
    }
    period = period_labels.get((posting.salary_period or "").lower())
    return f"{prefix}{amount}" + (f" ({period})" if period else "")


def _show_report(result: dict[str, Any]) -> None:
    analysis = result.get("analysis")
    report = result.get("report")
    if analysis is None or report is None:
        st.info("The run completed without a report to display.")
        return

    st.subheader("Market overview")
    st.write(report.summary)

    demand = analysis.demand
    st.subheader("Job demand")
    m1, m2, m3 = st.columns(3)
    m1.metric("Relevant unique postings", demand.relevant_postings)
    m2.metric("Dated postings", demand.dated_postings)
    recent_label = "Recent postings"
    m3.metric(recent_label, demand.recent_postings if demand.recent_postings is not None else "Unavailable")
    st.caption(f"Recent window: {demand.recent_window_days} days")
    if demand.date_distribution:
        st.dataframe(
            [{"Posting month": row.month, "Postings": row.posting_count} for row in demand.date_distribution],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No parseable posting dates were returned.")

    st.subheader("Top hiring companies")
    if demand.top_employers:
        st.dataframe(
            [{"Employer": item.name, "Relevant postings": item.posting_count} for item in demand.top_employers],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("Employer names were not available in the collected postings.")

    st.subheader("Salary analysis")
    salary_rows = [
        {"Company": posting.company or "Company not listed", "Salary": salary}
        for posting in result.get("job_postings", [])
        if (salary := _posting_salary(posting)) is not None
    ]
    if salary_rows:
        st.dataframe(
            salary_rows,
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No postings disclosed salary.")

    st.subheader("Most demanded skills")
    if analysis.skills:
        st.dataframe(
            [
                {"Skill": item.skill, "Postings": item.posting_count, "Share": f"{item.percentage:.1f}%"}
                for item in analysis.skills[:10]
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No skills could be identified from the collected descriptions.")
    if not report.run_notes.skill_analysis_complete:
        st.warning("Skill extraction was incomplete. Deterministic fallback results may be partial.")

    st.subheader("Hiring outlook")
    st.markdown(f"**{report.hiring_outlook}** — {report.outlook_reason}")

    st.subheader("Recommendations")
    rec = report.recommendations
    st.write(f"**Suggested title:** {rec.job_title}")
    st.write(f"**Suggested salary band:** {rec.salary_band or 'Unavailable from comparable salary evidence'}")
    st.write(f"**Skills to emphasize:** {', '.join(rec.top_skills) or 'No skills identified'}")

    col_json, col_markdown = st.columns(2)
    col_json.download_button(
        "Download JSON report",
        data=result.get("report_json", report.model_dump_json(indent=2)),
        file_name="talent_market_brief.json",
        mime="application/json",
        width="stretch",
    )
    col_markdown.download_button(
        "Download Markdown report",
        data=result.get("report_markdown", ""),
        file_name="talent_market_brief.md",
        mime="text/markdown",
        width="stretch",
    )

    with st.expander("Run notes"):
        notes = report.run_notes
        st.write(f"Fetched: {notes.postings_fetched} · Analyzed: {notes.postings_analysed}")
        st.write(f"Search broadening retries: {notes.broaden_attempts} · Skill batches: {notes.batch_count}")
        if notes.limits_reached:
            st.warning("; ".join(notes.limits_reached))
        if notes.errors:
            st.warning("One or more steps were incomplete. The downloadable report includes details.")


def _run_request(query: str, preferences: dict[str, str] | None = None) -> None:
    parsed = _parse_hiring_request(query)
    if parsed is None:
        st.session_state.scout_error = "Enter a role and location, for example: Data Analyst, Bangalore."
        return

    role, location = parsed
    preferences = preferences or {}
    experience = preferences.get("experience", st.session_state.get("scout_experience", "")).strip()
    work_mode = preferences.get("work_mode", st.session_state.get("scout_work_mode", "Unspecified"))
    currency = preferences.get("currency", st.session_state.get("scout_currency", "")).strip()
    mode_value = None if work_mode == "Unspecified" else work_mode.lower()
    request_text = ", ".join(
        value for value in [role, location, experience, work_mode, currency]
        if value and value != "Unspecified"
    )
    _append_chat_message("user", request_text)
    st.session_state.scout_error = None
    st.session_state.scout_result = None
    st.session_state.scout_backend_logs = []
    thread_id = str(uuid.uuid4())
    st.session_state.scout_conversation_id = thread_id
    st.session_state.scout_active_query = request_text

    try:
        request = HiringRequest(
            role=role,
            location=location,
            experience_level=experience or None,
            work_mode=mode_value,
            currency=currency or None,
            raw_text=request_text,
        )
        with st.status("Starting the market search…", expanded=True) as status:
            output = _run_graph_with_progress(
                get_graph(), new_request_state(request), _config(thread_id), status
            )
            status.update(
                label="Waiting for your input" if output.get("__interrupt__") else "Search complete",
                state="complete",
            )
        _accept_output(output, thread_id, request_text)
    except Exception:
        # Keep implementation details out of the UI; details remain in the terminal log.
        logger.exception("Talent market search failed")
        st.session_state.scout_error = (
            "The search could not complete. Check the Gemini and Adzuna configuration, then try again."
        )
        _append_chat_message("assistant", st.session_state.scout_error)


def _restore_recent(index: int) -> None:
    recent = st.session_state.scout_recent_runs[index]
    st.session_state.scout_result = recent["result"]
    st.session_state.scout_active_query = recent["query"]
    st.session_state.scout_pending_thread = None
    st.session_state.scout_pending_type = None
    st.session_state.scout_pending_plan = None
    st.session_state.scout_pending_questions = []
    st.session_state.scout_chat_messages = [
        {"role": "user", "content": recent["query"]},
        {"role": "assistant", "content": "The saved market brief is ready below."},
    ]


def _show_plan_approval(thread_id: str) -> None:
    payload = st.session_state.scout_pending_plan or {}
    plan = payload.get("plan", {})
    request = payload.get("request", {})
    with st.chat_message("assistant"):
        st.write("Review the exact search that will be sent to Adzuna. You can update the request before any postings are fetched.")
        with st.form(f"search_plan_approval_{thread_id}"):
            role = st.text_input("Job role", value=request.get("role", plan.get("query", "")))
            location = st.text_input("Location", value=request.get("location", plan.get("where", "")))
            country_options = {
                "United States": "us", "India": "in", "United Kingdom": "gb",
                "Canada": "ca", "Australia": "au", "Singapore": "sg",
                "Germany": "de", "France": "fr", "Netherlands": "nl",
                "New Zealand": "nz", "South Africa": "za", "Brazil": "br",
            }
            country_labels = list(country_options)
            current_country = next(
                (label for label, code in country_options.items() if code == plan.get("country")),
                "United States",
            )
            country = st.selectbox(
                "Adzuna country", country_labels,
                index=country_labels.index(current_country),
            )
            experience = st.text_input("Experience level", value=request.get("experience_level", ""))
            work_modes = ["Unspecified", "On-site", "Hybrid", "Remote"]
            current_mode = (request.get("work_mode") or "").lower()
            mode_labels = {"on-site": "On-site", "hybrid": "Hybrid", "remote": "Remote"}
            mode = st.selectbox(
                "Work mode", work_modes,
                index=work_modes.index(mode_labels.get(current_mode, "Unspecified")),
            )
            currency = st.text_input("Salary currency", value=request.get("currency", ""))
            title_values = [plan.get("query", "")]
            if plan.get("query_or"):
                title_values.extend(part.strip() for part in plan["query_or"].split(" | "))
            titles = st.text_input("Search title variations (comma separated)", value=", ".join(title_values))
            recency = st.number_input("Posting recency window (days)", min_value=1, max_value=90, value=int(plan.get("max_days_old", 30)))
            target = st.number_input("Target postings", min_value=1, max_value=500, value=int(plan.get("target_count", 25)))
            approve = st.form_submit_button("Approve plan and fetch", type="primary")
            edit = st.form_submit_button("Save edits and fetch")

    if approve or edit:
        changes = {
            "action": "edit" if edit else "approve",
            "role": role,
            "location": location,
            "country": country_options[country],
            "experience_level": experience,
            "work_mode": "" if mode == "Unspecified" else mode.lower(),
            "currency": currency,
            "titles": titles,
            "max_days_old": int(recency),
            "target_count": int(target),
        }
        _append_chat_message(
            "user",
            "Approved the search plan." if approve else f"Updated the search plan for **{role}** in **{location}**.",
        )
        try:
            prior_logs = st.session_state.get("scout_backend_logs", [])
            with st.status("Resuming the approved search…", expanded=True) as status:
                output = _run_graph_with_progress(
                    get_graph(), Command(resume=changes), _config(thread_id), status
                )
                if output.get("backend_logs") is None:
                    output["backend_logs"] = prior_logs
                status.update(
                    label="Waiting for your input" if output.get("__interrupt__") else "Search complete",
                    state="complete",
                )
            _accept_output(output, thread_id)
            st.rerun()
        except Exception:
            logger.exception("Search plan approval failed")
            st.session_state.scout_error = "The search plan could not continue. Review the details or start a new search."
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")
    st.markdown(
        """<style>
        [data-testid="stSidebar"] {background:#111111;}
        .scout-brand {font-size:1.15rem;font-weight:650;padding:.2rem 0 1rem;}
        .scout-home {height:28vh;display:flex;align-items:center;justify-content:center;
                     font-size:2rem;font-weight:500;color:#e8e8e8;}
        </style>""",
        unsafe_allow_html=True,
    )

    if "scout_chat_messages" not in st.session_state:
        _start_new_conversation()
    for key, default in {
        "scout_pending_thread": None,
        "scout_pending_type": None,
        "scout_pending_plan": None,
        "scout_pending_questions": [],
        "scout_result": None,
        "scout_error": None,
        "scout_backend_logs": [],
    }.items():
        st.session_state.setdefault(key, default)
    if "scout_conversation_id" not in st.session_state:
        st.session_state.scout_conversation_id = str(uuid.uuid4())

    with st.sidebar:
        st.markdown('<div class="scout-brand">📊 Talent Market Scout</div>', unsafe_allow_html=True)
        if st.button("＋  New search", type="primary", width="stretch"):
            _start_new_conversation()
            st.rerun()
        st.markdown("**Preferences**")
        st.text_input("Experience level", placeholder="e.g. 2–5 years", key="scout_experience")
        st.selectbox("Work mode", ["Unspecified", "On-site", "Hybrid", "Remote"], key="scout_work_mode")
        st.text_input("Salary currency", placeholder="e.g. INR", key="scout_currency")
        st.divider()
        st.caption("Recents")
        recents = st.session_state.setdefault("scout_recent_runs", [])
        if not recents:
            st.caption("Completed searches will appear here.")
        for index, recent in enumerate(recents):
            if st.button(recent["query"], key=f"recent_{recent['id']}", width="stretch"):
                _restore_recent(index)
                st.rerun()

    _show_chat_history()

    if st.session_state.scout_pending_thread:
        _show_backend_logs()
        if st.session_state.get("scout_pending_type") == "search_plan_approval":
            _show_plan_approval(st.session_state.scout_pending_thread)
            return
        with st.chat_message("assistant"):
            st.write("Answer the clarification questions to continue this same search.")
            answers: list[str] = []
            thread_id = st.session_state.scout_pending_thread
            with st.form("clarification_form"):
                for index, question in enumerate(st.session_state.scout_pending_questions):
                    answers.append(st.text_input(question, key=f"clarification_{thread_id}_{index}"))
                resume = st.form_submit_button("Continue search", type="primary")
        if resume:
            thread_id = st.session_state.scout_pending_thread
            answer_text = "\n".join(
                f"{question} {answer.strip()}"
                for question, answer in zip(st.session_state.scout_pending_questions, answers)
                if answer.strip()
            )
            _append_chat_message("user", answer_text or "Continue with the current details.")
            try:
                prior_logs = st.session_state.get("scout_backend_logs", [])
                with st.status("Resuming the saved search…", expanded=True) as status:
                    output = _run_graph_with_progress(
                        get_graph(), Command(resume={"answers": answers}),
                        _config(thread_id), status,
                    )
                    if output.get("backend_logs") is None:
                        output["backend_logs"] = prior_logs
                    status.update(
                    label="Waiting for your input" if output.get("__interrupt__") else "Search complete",
                        state="complete",
                    )
                _accept_output(output, thread_id)
                st.rerun()
            except Exception:
                st.session_state.scout_error = (
                    "The search could not continue. Check the API configuration and try starting a new search."
                )
                _append_chat_message("assistant", st.session_state.scout_error)
                st.session_state.scout_pending_thread = None
                st.session_state.scout_pending_type = None
                st.session_state.scout_pending_plan = None
                st.session_state.scout_pending_questions = []
                st.rerun()
        return

    if st.session_state.scout_result:
        _show_backend_logs()
        st.divider()
        _show_report(st.session_state.scout_result)
    else:
        if not st.session_state.scout_chat_messages:
            st.markdown('<div class="scout-home">Where should we begin?</div>', unsafe_allow_html=True)
        with st.form(f"hiring_request_form_{st.session_state.scout_conversation_id}"):
            role = st.text_input("Job role", placeholder="Backend Engineer")
            location = st.text_input("Location", placeholder="Bangalore")
            experience = st.text_input("Experience level", placeholder="2–5 years")
            work_mode = st.selectbox("Work mode", ["Unspecified", "On-site", "Hybrid", "Remote"])
            currency = st.text_input("Salary currency (optional)", placeholder="INR")
            submitted = st.form_submit_button("Start market research", type="primary", width="stretch")
        if submitted:
            if not role.strip() or not location.strip():
                st.error("Enter both a job role and a location to start the search.")
            else:
                _run_request(
                    f"{role.strip()}, {location.strip()}",
                    preferences={
                        "experience": experience,
                        "work_mode": work_mode,
                        "currency": currency,
                    },
                )
                st.rerun()

    if st.session_state.scout_error:
        st.error(st.session_state.scout_error)


if __name__ == "__main__":
    main()
