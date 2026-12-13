"""Generate two bounded example runs from Adzuna and the configured Gemini models."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graph.workflow import Command, build_graph, new_request_state
from models import HiringRequest
from tools.jobs_api import fetch_job_postings


SAMPLES = Path(__file__).resolve().parent


def run_sample(name: str, request: HiringRequest, answers: list[str] | None = None) -> None:
    def one_page(plan):
        return fetch_job_postings(plan, max_pages=1)

    graph = build_graph(jobs_fetcher=one_page)
    state = new_request_state(request)
    # Keep example generation bounded and prevent graph-level repeat searches.
    state["search_target_postings"] = 10
    state["search_min_postings"] = 1
    state["search_max_retries"] = 0
    state["max_postings"] = 50
    thread_id = f"sample-{name}"
    config = {"configurable": {"thread_id": thread_id}}
    output = graph.invoke(state, config)
    questions: list[str] = []
    if output.get("__interrupt__"):
        questions = output["__interrupt__"][0].value.get("questions", [])
        if answers is None:
            raise RuntimeError(f"{name} requires clarification answers")
        output = graph.invoke(Command(resume={"answers": answers}), config)

    report = output["report"].model_dump(mode="json")
    actual_count = len(output.get("job_postings", []))
    artifact = {
        "sample_metadata": {
            "scenario": name,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "posting_source": "Adzuna Jobs API; one page maximum per run",
            "real_postings_collected": actual_count,
            "llm_skill_extraction": "configured Gemini model with deterministic fallback on failure",
            "synthetic_fixture": False,
            "questions_asked": questions,
            "clarification_answers": answers or [],
        },
        "final_report": report,
    }
    (SAMPLES / f"{name}.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    question_lines = ["## Clarification questions", ""]
    if questions:
        question_lines.extend(f"- {question}" for question in questions)
    else:
        question_lines.append("No clarification was needed.")
    question_lines.extend(["", "## Answers", ""])
    if answers:
        question_lines.extend(f"- {answer}" for answer in answers)
    else:
        question_lines.append("No answers were needed.")
    question_lines.extend([
        "", f"_Source: Adzuna Jobs API, capped at one page; {actual_count} relevant unique postings retained._",
        "_The skill analysis uses the configured Gemini model when available; fallback and limitations are recorded in run notes._",
        "", output["report_markdown"],
    ])
    (SAMPLES / f"{name}.md").write_text("\n".join(question_lines), encoding="utf-8")
    print(f"{name}: {actual_count} postings; report written")


if __name__ == "__main__":
    run_sample("clear_data_analyst_bangalore", HiringRequest(
        role="Data Analyst", location="Bangalore"
    ))
    run_sample(
        "clarified_engineer_texas",
        HiringRequest(role="Engineer", location="Texas"),
        answers=["Backend Engineer", "Austin", "2-5 years"],
    )
