"""Evidence-backed Pydantic market brief and Markdown rendering."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from models import Insight, MarketAnalysis, MarketBrief, Recommendations, RunNotes

logger = logging.getLogger(__name__)

# Transparent confidence bands used throughout insight creation:
# High >=20 evidence postings; Medium 8-19; Low 1-7. Zero evidence is Low.
CONFIDENCE_HIGH_MIN = 20
CONFIDENCE_MEDIUM_MIN = 8

# The outlook uses multiple employer-side signals; it cannot measure candidate supply.
HARD_TO_FILL_MIN_POSTINGS = 20
HARD_TO_FILL_MIN_RECENT_SHARE = 0.50
HARD_TO_FILL_MIN_EMPLOYERS = 5
FAVOURABLE_MIN_POSTINGS = 8
FAVOURABLE_MAX_RECENT_SHARE = 0.25
FAVOURABLE_MAX_EMPLOYERS = 2


class NarrativeSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1, max_length=1200)


def confidence_for(supporting_postings: int) -> tuple[str, str]:
    if supporting_postings >= CONFIDENCE_HIGH_MIN:
        return "High", "Supported by at least 20 postings."
    if supporting_postings >= CONFIDENCE_MEDIUM_MIN:
        return "Medium", "Supported by 8-19 postings; evidence is directional."
    return "Low", f"Supported by {supporting_postings} postings; treat as directional."


def hiring_outlook_for(analysis: MarketAnalysis) -> tuple[str, str]:
    """Classify observed demand using posting volume, recency, and employer spread.

    These are directional employer-side proxies, not a measurement of
    candidate supply or actual time-to-fill.
    """
    demand = analysis.demand
    total = demand.relevant_postings
    dated = demand.dated_postings
    recent = demand.recent_postings or 0
    recent_share = recent / dated if dated else None
    employer_count = demand.named_employer_count or len(demand.top_employers)
    leading_employer_share = (
        demand.top_employers[0].posting_count / total
        if total and demand.top_employers
        else None
    )
    limitation = (
        " Vacancy data is employer-side and cannot establish candidate availability "
        "or hiring difficulty without supply-side and time-to-fill evidence."
    )

    if (
        total >= HARD_TO_FILL_MIN_POSTINGS
        and dated >= HARD_TO_FILL_MIN_POSTINGS
        and recent_share is not None
        and recent_share >= HARD_TO_FILL_MIN_RECENT_SHARE
        and employer_count >= HARD_TO_FILL_MIN_EMPLOYERS
        and leading_employer_share is not None
        and leading_employer_share <= 0.50
    ):
        return (
            "Hard to fill",
            f"High observed demand: {total} relevant postings, {recent}/{dated} dated postings recent, "
            f"across {employer_count} named employers.{limitation}",
        )

    if (
        total >= FAVOURABLE_MIN_POSTINGS
        and dated >= FAVOURABLE_MIN_POSTINGS
        and recent_share is not None
        and recent_share <= FAVOURABLE_MAX_RECENT_SHARE
        and employer_count <= FAVOURABLE_MAX_EMPLOYERS
        and leading_employer_share is not None
        and leading_employer_share >= 0.50
    ):
        return (
            "Favourable",
            f"Observed recent demand is low ({recent}/{dated} dated postings) and concentrated among "
            f"{employer_count} named employers, suggesting fewer active employer-side signals.{limitation}",
        )

    recent_text = f"{recent}/{dated} dated postings are recent" if dated else "posting dates are unavailable"
    return (
        "Competitive",
        f"Evidence is mixed or limited: {total} relevant postings, {recent_text}, and "
        f"{employer_count} named employers.{limitation}",
    )


def _narrative(
    analysis: MarketAnalysis,
    *,
    role: str,
    location: str,
    llm: Any = None,
) -> tuple[str, str | None, int]:
    skills = [skill.skill for skill in analysis.skills[:5]]
    salary_groups = [
        {"currency": group.currency, "median": group.median_annual, "p25": group.p25_annual,
         "p75": group.p75_annual, "usable_count": group.usable_count}
        for group in analysis.compensation.groups
    ]
    context = {
        "role": role,
        "location": location,
        "relevant_postings": analysis.demand.relevant_postings,
        "recent_postings": analysis.demand.recent_postings,
        "salary_groups": salary_groups,
        "top_skills": skills,
    }
    if llm is not None:
        try:
            structured = llm.with_structured_output(NarrativeSummary)
            result = structured.invoke(
                "Write a concise, evidence-bound 2-3 sentence market summary using only this "
                "aggregate JSON. Do not add numeric claims, candidate-supply claims, salary "
                "claims absent from the inputs, or unsupported causal explanations. "
                f"Aggregate: {json.dumps(context, ensure_ascii=False)}"
            )
            validated = result if isinstance(result, NarrativeSummary) else NarrativeSummary.model_validate(result)
            return validated.summary.strip(), None, 1
        except Exception as exc:
            logger.warning("Narrative generation failed type=%s", type(exc).__name__)
            error = f"Narrative generation failed ({type(exc).__name__}); deterministic summary used."
    else:
        error = None

    summary = f"This scan covers {role} opportunities in {location}. "
    if skills:
        summary += f"Commonly requested capabilities include {', '.join(skills[:3])}. "
    if analysis.compensation.disclosed_count:
        summary += "Salary disclosures are present, but pay comparisons are separated by currency and period."
    else:
        summary += "Salary information was not disclosed in the collected postings."
    return summary, error, 1 if llm is not None else 0


def _salary_recommendation(analysis: MarketAnalysis, preferred_currency: str | None) -> str | None:
    groups = [group for group in analysis.compensation.groups if group.usable_count and group.currency]
    if preferred_currency:
        preferred = [group for group in groups if group.currency == preferred_currency.upper()]
        selected = preferred[0] if len(preferred) == 1 else None
    else:
        selected = groups[0] if len(groups) == 1 else None
    if selected is None or selected.p25_annual is None or selected.p75_annual is None:
        return None
    return f"{selected.currency} {selected.p25_annual:,.0f}-{selected.p75_annual:,.0f} annual"


def create_market_brief(
    analysis: MarketAnalysis,
    *,
    role: str,
    location: str,
    run_notes: RunNotes,
    preferred_currency: str | None = None,
    narrative_llm: Any = None,
) -> MarketBrief:
    """Build one validated brief; all numeric findings carry evidence IDs."""
    insights: list[Insight] = []
    demand = analysis.demand
    conf, why = confidence_for(demand.relevant_postings)
    insights.append(Insight(
        finding=f"Collected {demand.relevant_postings} relevant unique job postings for {role} in {location}.",
        confidence=conf,
        posting_count=demand.relevant_postings,
        justification=why + " Count is computed after normalization, deduplication, and relevance filtering.",
        posting_ids=analysis.posting_ids,
    ))
    if demand.recent_postings is not None:
        conf, why = confidence_for(len(demand.recent_posting_ids))
        insights.append(Insight(
            finding=f"{demand.recent_postings} dated postings fall within the last {demand.recent_window_days} days.",
            confidence=conf,
            posting_count=demand.recent_postings,
            justification=why + " Recent activity uses parseable posting dates and a rolling window.",
            posting_ids=demand.recent_posting_ids,
        ))
    for month in demand.date_distribution:
        conf, why = confidence_for(month.posting_count)
        insights.append(Insight(
            finding=f"{month.posting_count} postings were published in {month.month}.",
            confidence=conf,
            posting_count=month.posting_count,
            justification=why + " Posting month is derived from the source publication date.",
            posting_ids=month.posting_ids,
        ))
    for employer in demand.top_employers:
        conf, why = confidence_for(employer.posting_count)
        insights.append(Insight(
            finding=f"{employer.name} appears most often among named employers ({employer.posting_count} postings).",
            confidence=conf,
            posting_count=employer.posting_count,
            justification=why + " Employer counts are computed once per unique posting.",
            posting_ids=employer.posting_ids,
        ))

    for group in analysis.compensation.groups:
        if not group.usable_count:
            continue
        conf, why = confidence_for(group.usable_count)
        insights.append(Insight(
            finding=(
                f"{group.currency} annualized midpoint median is {group.median_annual:,.0f}; "
                f"middle 50% is {group.p25_annual:,.0f}-{group.p75_annual:,.0f} "
                f"from {group.usable_count} usable salary disclosures."
            ),
            confidence=conf,
            posting_count=group.usable_count,
            justification=why + " Salary range endpoints are reduced to a midpoint, annualized by the stated period, and never combined across currencies.",
            posting_ids=group.posting_ids,
        ))
    if demand.relevant_postings:
        disclosed_ids = [
            posting_id for group in analysis.compensation.groups
            for posting_id in group.disclosed_posting_ids
        ]
        disclosed_count = analysis.compensation.disclosed_count
        conf, why = confidence_for(disclosed_count)
        share = analysis.compensation.disclosure_share or 0.0
        insights.append(Insight(
            finding=f"{share:.1%} of relevant postings disclosed at least one salary bound.",
            confidence=conf,
            posting_count=disclosed_count,
            justification=why + " Missing salaries are excluded, not treated as zero.",
            posting_ids=disclosed_ids,
        ))
    for skill in analysis.skills[:5]:
        conf, why = confidence_for(skill.posting_count)
        insights.append(Insight(
            finding=f"{skill.skill} appears in {skill.posting_count} postings ({skill.percentage:.1f}%).",
            confidence=conf,
            posting_count=skill.posting_count,
            justification=why + " Each skill is counted once per posting after alias normalization.",
            posting_ids=skill.posting_ids,
        ))

    summary, narrative_error, narrative_calls = _narrative(
        analysis, role=role, location=location, llm=narrative_llm
    )
    notes = run_notes.model_copy(deep=True)
    notes.llm_calls += narrative_calls
    if narrative_error:
        notes.errors.append(narrative_error)
    if not analysis.skills_complete:
        notes.skill_analysis_complete = False
        if "Skill extraction was partially incomplete; deterministic fallback used for failed batches." not in notes.limits_reached:
            notes.limits_reached.append("Skill extraction was partially incomplete; deterministic fallback used for failed batches.")
    top_skills = [skill.skill for skill in analysis.skills[:5]]
    outlook, outlook_reason = hiring_outlook_for(analysis)
    return MarketBrief(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=role,
            salary_band=_salary_recommendation(analysis, preferred_currency),
            top_skills=top_skills,
        ),
        hiring_outlook=outlook,
        outlook_reason=outlook_reason,
        run_notes=notes,
    )


def render_report_markdown(report: MarketBrief) -> str:
    """Render a readable Markdown report from a validated schema instance."""
    lines = [
        f"# Talent Market Brief: {report.recommendations.job_title}",
        "",
        "## Summary",
        report.summary,
        "",
        "## Market insights",
    ]
    for insight in report.insights:
        lines.extend([
            f"- **{insight.confidence} confidence:** {insight.finding}",
            f"  - Support: {insight.posting_count} postings. {insight.justification}",
        ])
    lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested title:** {report.recommendations.job_title}",
        f"- **Salary band:** {report.recommendations.salary_band or 'Unavailable from comparable salary evidence'}",
        f"- **Skills to emphasize:** {', '.join(report.recommendations.top_skills) or 'No skills could be identified'}",
        "",
        "## Hiring outlook",
        f"**{report.hiring_outlook}.** {report.outlook_reason}",
        "",
        "## Run notes",
        f"- Fetched: {report.run_notes.postings_fetched}",
        f"- Analyzed: {report.run_notes.postings_analysed}",
        f"- Search broadening retries: {report.run_notes.broaden_attempts}",
        f"- Skill extraction complete: {report.run_notes.skill_analysis_complete}",
    ])
    if report.run_notes.limits_reached:
        lines.append("- Limits: " + "; ".join(report.run_notes.limits_reached))
    if report.run_notes.errors:
        lines.append("- Errors: " + "; ".join(report.run_notes.errors))
    lines.append("")
    return "\n".join(lines)


def report_json(report: MarketBrief) -> str:
    """Validate then serialize the JSON deliverable."""
    validated = MarketBrief.model_validate(report.model_dump())
    return validated.model_dump_json(indent=2)


__all__ = [
    "CONFIDENCE_HIGH_MIN", "CONFIDENCE_MEDIUM_MIN", "NarrativeSummary",
    "confidence_for", "create_market_brief", "hiring_outlook_for",
    "render_report_markdown", "report_json",
]
