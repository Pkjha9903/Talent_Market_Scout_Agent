"""Streamlit interface for the Talent Market Scout Agent."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from graph.workflow import build_graph, new_request_state
from models import HiringRequest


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


def _accept_output(output: dict[str, Any], thread_id: str) -> None:
    if output.get("backend_logs") is not None:
        st.session_state.scout_backend_logs = output["backend_logs"]
    interrupts = output.get("__interrupt__") or []
    if interrupts:
        payload = interrupts[0].value
        st.session_state.scout_pending_thread = thread_id
        st.session_state.scout_pending_questions = payload.get("questions", [])
        st.session_state.scout_result = None
        st.session_state.scout_error = None
        question_text = "I need a little more detail before searching:\n\n" + "\n".join(
            f"{index}. {question}"
            for index, question in enumerate(st.session_state.scout_pending_questions, start=1)
        )
        _append_chat_message("assistant", question_text)
        return

    st.session_state.scout_pending_thread = None
    st.session_state.scout_pending_questions = []
    st.session_state.scout_result = output
    st.session_state.scout_error = None
    report = output.get("report")
    if report is not None:
        _append_chat_message(
            "assistant",
            f"The market brief for **{report.recommendations.job_title}** is ready. Review the report below.",
        )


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
            use_container_width=True,
        )
    else:
        st.caption("No parseable posting dates were returned.")

    st.subheader("Top hiring companies")
    if demand.top_employers:
        st.dataframe(
            [{"Employer": item.name, "Relevant postings": item.posting_count} for item in demand.top_employers],
            hide_index=True,
            use_container_width=True,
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
            use_container_width=True,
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
            use_container_width=True,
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
        use_container_width=True,
    )
    col_markdown.download_button(
        "Download Markdown report",
        data=result.get("report_markdown", ""),
        file_name="talent_market_brief.md",
        mime="text/markdown",
        use_container_width=True,
    )

    with st.expander("Run notes"):
        notes = report.run_notes
        st.write(f"Fetched: {notes.postings_fetched} · Analyzed: {notes.postings_analysed}")
        st.write(f"Search broadening retries: {notes.broaden_attempts} · Skill batches: {notes.batch_count}")
        if notes.limits_reached:
            st.warning("; ".join(notes.limits_reached))
        if notes.errors:
            st.warning("One or more steps were incomplete. The downloadable report includes details.")


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")
    st.title("Talent Market Scout")
    st.caption("Evidence-backed hiring market research, with a human clarification step when needed.")

    if "scout_pending_thread" not in st.session_state:
        st.session_state.scout_pending_thread = None
        st.session_state.scout_pending_questions = []
        st.session_state.scout_result = None
        st.session_state.scout_error = None
        st.session_state.scout_backend_logs = []
    if "scout_chat_messages" not in st.session_state:
        st.session_state.scout_chat_messages = [{
            "role": "assistant",
            "content": "Tell me what role and location you want to research. Use the fields below to include optional details.",
        }]
    if "scout_conversation_id" not in st.session_state:
        st.session_state.scout_conversation_id = str(uuid.uuid4())

    _show_chat_history()

    if st.session_state.scout_pending_thread:
        _show_backend_logs()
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
                with st.status("Resuming the saved search…", expanded=False) as status:
                    output = get_graph().invoke(
                        Command(resume={"answers": answers}),
                        _config(thread_id),
                    )
                    if output.get("backend_logs") is None:
                        output["backend_logs"] = prior_logs
                    status.update(
                        label="Search paused for another clarification" if output.get("__interrupt__") else "Search complete",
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
                st.session_state.scout_pending_questions = []
                st.rerun()
        return

    if st.session_state.scout_result:
        _show_backend_logs()
        st.divider()
        _show_report(st.session_state.scout_result)
        if st.button("Start a new conversation", type="secondary"):
            st.session_state.scout_pending_thread = None
            st.session_state.scout_pending_questions = []
            st.session_state.scout_result = None
            st.session_state.scout_error = None
            st.session_state.scout_backend_logs = []
            st.session_state.scout_conversation_id = str(uuid.uuid4())
            st.session_state.scout_chat_messages = [{
                "role": "assistant",
                "content": "Tell me what role and location you want to research. Use the fields below to include optional details.",
            }]
            st.rerun()
        return

    with st.chat_message("assistant"):
        st.write("What role and location should I research?")
        conversation_id = st.session_state.scout_conversation_id
        with st.form(f"hiring_request_form_{conversation_id}"):
            role = st.text_input("Job role", placeholder="Backend Engineer", key=f"role_{conversation_id}")
            location = st.text_input("Location", placeholder="Bangalore", key=f"location_{conversation_id}")
            experience_level = st.text_input("Experience level", placeholder="2–5 years", key=f"experience_{conversation_id}")
            work_mode = st.selectbox("Work mode", ["Unspecified", "On-site", "Hybrid", "Remote"], key=f"work_mode_{conversation_id}")
            currency = st.text_input("Salary currency (optional)", placeholder="INR", key=f"currency_{conversation_id}")
            submitted = st.form_submit_button("Send request", type="primary", use_container_width=True)

    if submitted:
        if not role.strip() or not location.strip():
            st.error("Enter both a job role and a location to start the search.")
        else:
            st.session_state.scout_result = None
            st.session_state.scout_error = None
            st.session_state.scout_backend_logs = []
            request_text = ", ".join(
                value for value in [role.strip(), location.strip(), experience_level.strip(), work_mode, currency.strip()]
                if value and value != "Unspecified"
            )
            _append_chat_message("user", request_text)
            mode_value = None if work_mode == "Unspecified" else work_mode.lower()
            try:
                request = HiringRequest(
                    role=role,
                    location=location,
                    experience_level=experience_level or None,
                    work_mode=mode_value,
                    currency=currency or None,
                    raw_text=request_text,
                )
                thread_id = str(uuid.uuid4())
                with st.status("Starting the market search…", expanded=False) as status:
                    output = get_graph().invoke(
                        new_request_state(request),
                        _config(thread_id),
                    )
                    status.update(label="Search paused for clarification" if output.get("__interrupt__") else "Search complete", state="complete")
                _accept_output(output, thread_id)
                st.rerun()
            except Exception:
                st.session_state.scout_error = (
                    "The search could not start. Confirm the Gemini and Adzuna credentials and installed dependencies."
                )
                _append_chat_message("assistant", st.session_state.scout_error)
                st.rerun()

    if st.session_state.scout_error:
        st.error(st.session_state.scout_error)


if __name__ == "__main__":
    main()
