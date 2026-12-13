import os
import unittest
from datetime import date
from unittest.mock import patch
from pydantic import ValidationError

from models import JobPosting, RunNotes
from services.market_analyzer import (
    PostingSkills,
    SkillBatchResponse,
    analyze_market,
    estimate_input_tokens,
    make_batches,
)
from services.report_generation import (
    create_market_brief,
    hiring_outlook_for,
    render_report_markdown,
    report_json,
)


def job(
    identifier,
    *,
    title="Backend Engineer",
    company="Acme",
    location="Bangalore",
    created="2026-12-10",
    salary_min=100000,
    salary_max=120000,
    currency="INR",
    period="annual",
    description="Python PostgreSQL Postgres communication",
):
    return JobPosting(
        id=identifier, title=title, company=company, location=location,
        created=created, salary_min=salary_min, salary_max=salary_max,
        salary_currency=currency, salary_period=period,
        description_snippet=description, country="in",
    )


def skills_for(batch):
    return SkillBatchResponse(results=[
        PostingSkills(posting_id=posting.id, skills=["Postgres", "PostgreSQL", "Python"])
        for posting in batch
    ])


class MarketAnalysisTests(unittest.TestCase):
    def test_hiring_outlook_uses_volume_recency_and_employer_spread(self):
        broad_recent_demand = [
            job(f"recent-{index}", company=f"Employer {index}", created="2026-12-10")
            for index in range(20)
        ]
        hard_analysis, _ = analyze_market(
            broad_recent_demand,
            skill_extractor=skills_for,
            as_of=date(2026, 12, 13),
        )
        outlook, reason = hiring_outlook_for(hard_analysis)
        self.assertEqual(outlook, "Hard to fill")
        self.assertIn("20 relevant postings", reason)
        self.assertIn("candidate availability", reason)

        cooling_concentrated_demand = [
            job(
                f"cooling-{index}",
                company="Employer A" if index < 4 else "Employer B",
                created="2026-11-01",
            )
            for index in range(8)
        ]
        favourable_analysis, _ = analyze_market(
            cooling_concentrated_demand,
            skill_extractor=skills_for,
            as_of=date(2026, 12, 13),
        )
        outlook, reason = hiring_outlook_for(favourable_analysis)
        self.assertEqual(outlook, "Favourable")
        self.assertIn("0/8", reason)

        mixed_analysis, _ = analyze_market(
            [job("mixed-1"), job("mixed-2", company="Other")],
            skill_extractor=skills_for,
            as_of=date(2026, 12, 13),
        )
        self.assertEqual(hiring_outlook_for(mixed_analysis)[0], "Competitive")

    def test_demand_compensation_and_skill_stats_are_deterministic(self):
        postings = [
            job("1", company="Acme", salary_min=100, salary_max=200, currency="USD", period="hourly"),
            job("2", company="Acme", salary_min=120000, salary_max=140000, currency="USD", period="annual"),
            job("3", company="Beta", salary_min=90000, salary_max=100000, currency="INR", period="annual"),
            job("4", company=None, salary_min=None, salary_max=None, currency=None, period=None,
                created="not-a-date", description="No listed salary"),
        ]
        analysis, metrics = analyze_market(
            postings, skill_extractor=skills_for, as_of=date(2026, 12, 13)
        )
        self.assertEqual(analysis.demand.relevant_postings, 4)
        self.assertEqual(analysis.demand.dated_postings, 3)
        self.assertEqual(analysis.demand.recent_postings, 3)
        self.assertEqual(analysis.demand.top_employers[0].name, "Acme")
        self.assertEqual(analysis.demand.top_employers[0].posting_ids, ["1", "2"])
        self.assertEqual(analysis.demand.date_distribution[0].month, "2026-12")
        self.assertEqual(analysis.compensation.disclosed_count, 3)
        self.assertEqual(analysis.compensation.disclosure_share, 0.75)
        self.assertEqual({group.currency for group in analysis.compensation.groups}, {"USD", "INR"})
        usd = next(group for group in analysis.compensation.groups if group.currency == "USD")
        self.assertEqual(usd.usable_count, 2)
        self.assertEqual(usd.median_annual, 221000)
        self.assertEqual(usd.p25_annual, 175500)
        self.assertEqual(usd.p75_annual, 266500)
        self.assertEqual(usd.posting_ids, ["1", "2"])
        skills = {skill.skill: skill for skill in analysis.skills}
        self.assertEqual(skills["PostgreSQL"].posting_count, 4)
        self.assertEqual(skills["PostgreSQL"].percentage, 100.0)
        self.assertEqual(skills["PostgreSQL"].posting_ids, ["1", "2", "3", "4"])
        self.assertEqual(metrics["batch_count"], 1)

    def test_unknown_period_is_excluded_not_zero_and_currency_groups_stay_separate(self):
        postings = [
            job("a", salary_min=1000, salary_max=2000, currency="USD", period=None),
            job("b", salary_min=1000, salary_max=2000, currency="EUR", period="monthly"),
        ]
        analysis, _ = analyze_market(postings, skill_extractor=skills_for)
        self.assertEqual(analysis.compensation.usable_count, 1)
        self.assertEqual(analysis.compensation.excluded_unusable_count, 1)
        self.assertEqual(analysis.compensation.currency, "EUR")  # only EUR has usable annualized data
        self.assertEqual(len(analysis.compensation.groups), 2)
        eur = next(group for group in analysis.compensation.groups if group.currency == "EUR")
        self.assertEqual(eur.median_annual, 18000)
        self.assertIsNone(_group(analysis, "USD").median_annual)

    def test_batches_obey_count_and_estimated_token_budget_over_200_postings(self):
        postings = [job(str(index), description="Python " * 80) for index in range(205)]
        batches = make_batches(postings, batch_size=25, token_budget=2500, description_chars=400)
        self.assertEqual(sum(map(len, batches)), 205)
        self.assertTrue(all(len(batch) <= 25 for batch in batches))
        self.assertTrue(all(estimate_input_tokens(batch, 400) <= 2500 for batch in batches))

    def test_successful_batches_are_not_repeated_when_one_batch_retries(self):
        postings = [job("one"), job("two"), job("three")]
        attempts = {}

        def flaky_extractor(batch):
            key = batch[0].id
            attempts[key] = attempts.get(key, 0) + 1
            if key == "two" and attempts[key] == 1:
                raise RuntimeError("temporary model error")
            return skills_for(batch)

        with patch.dict(os.environ, {"LLM_BATCH_SIZE": "1", "LLM_MAX_RETRIES": "1"}):
            analysis, metrics = analyze_market(postings, skill_extractor=flaky_extractor)
        self.assertEqual(attempts, {"one": 1, "two": 2, "three": 1})
        self.assertTrue(analysis.skills_complete)
        self.assertEqual(metrics["llm_retries"], 1)
        self.assertEqual(metrics["batch_count"], 3)

    def test_failed_batch_uses_fallback_and_marks_analysis_incomplete(self):
        with patch.dict(os.environ, {"LLM_BATCH_SIZE": "1", "LLM_MAX_RETRIES": "1"}):
            analysis, metrics = analyze_market(
                [job("failed", description="Python services")],
                skill_extractor=lambda batch: (_ for _ in ()).throw(RuntimeError("offline")),
            )
        self.assertFalse(analysis.skills_complete)
        self.assertEqual(analysis.failed_skill_batches, [1])
        self.assertFalse(metrics["skill_analysis_complete"])
        self.assertEqual(metrics["llm_retries"], 1)
        self.assertIn("Python", {skill.skill for skill in analysis.skills})
        self.assertTrue(metrics["errors"])

    def test_final_report_is_valid_json_markdown_and_traces_insight_ids(self):
        analysis, _ = analyze_market([job("r1"), job("r2")], skill_extractor=skills_for)
        brief = create_market_brief(
            analysis,
            role="Backend Engineer",
            location="Bangalore",
            run_notes=RunNotes(postings_fetched=2, postings_analysed=2),
        )
        encoded = report_json(brief)
        self.assertIn('"hiring_outlook": "Competitive"', encoded)
        self.assertEqual(brief.recommendations.salary_band.startswith("INR "), True)
        self.assertIn("candidate availability", brief.outlook_reason)
        for insight in brief.insights:
            self.assertLessEqual(insight.posting_count, len(insight.posting_ids))
        markdown = render_report_markdown(brief)
        self.assertIn("## Market insights", markdown)
        self.assertIn("## Hiring outlook", markdown)

    def test_report_schema_rejects_invalid_hiring_outlook(self):
        analysis, _ = analyze_market([job("schema")], skill_extractor=skills_for)
        brief = create_market_brief(
            analysis, role="Backend Engineer", location="Bangalore", run_notes=RunNotes()
        )
        invalid = brief.model_dump()
        invalid["hiring_outlook"] = "Very Hard"
        with self.assertRaises(ValidationError):
            type(brief).model_validate(invalid)


def _group(analysis, currency):
    return next(group for group in analysis.compensation.groups if group.currency == currency)


if __name__ == "__main__":
    unittest.main()
