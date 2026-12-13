import unittest
import json

from langgraph.types import Command

from graph.workflow import build_graph, new_request_state
from models import HiringRequest, JobPosting
from services.market_analyzer import PostingSkills, SkillBatchResponse


def fixture_extractor(batch):
    return SkillBatchResponse(results=[PostingSkills(posting_id=item.id, skills=[]) for item in batch])


class WorkflowTests(unittest.TestCase):
    def test_scenario_a_data_analyst_bangalore_completes_without_clarification(self):
        def sample_jobs(plan):
            return [JobPosting(
                id="sample-data-analyst-1", title="Data Analyst", company="Example Analytics",
                location="Bangalore", country="in", created="2026-12-01",
                description_snippet="SQL Python Tableau analytics",
            )]

        graph = build_graph(jobs_fetcher=sample_jobs, skill_extractor=fixture_extractor)
        state = new_request_state(HiringRequest(role="Data Analyst", location="Bangalore"))
        state["search_min_postings"] = 1
        result = graph.invoke(state, {"configurable": {"thread_id": "scenario-a-data-analyst"}})

        self.assertNotIn("__interrupt__", result)
        self.assertEqual(result["search_plan"].query, "Data Analyst")
        self.assertEqual(len(result["job_postings"]), 1)
        self.assertIsNotNone(result["analysis"])
        self.assertTrue(result["report_json"])
        self.assertTrue(result["report_markdown"])

    def test_clear_request_skips_clarification_and_plans_search(self):
        graph = build_graph(jobs_fetcher=lambda plan: [], skill_extractor=fixture_extractor)
        config = {"configurable": {"thread_id": "clear-request"}}
        updates = list(
            graph.stream(
                new_request_state(
                    HiringRequest(
                        role="Backend Engineer",
                        location="Bangalore",
                        experience_level="2-5 years",
                        work_mode="hybrid",
                    )
                ),
                config,
                stream_mode="updates",
            )
        )
        completed_nodes = {node for update in updates for node in update}
        self.assertNotIn("clarify_request", completed_nodes)
        self.assertIn("plan_search", completed_nodes)


    def test_ambiguous_request_interrupts_and_resumes_same_thread(self):
        graph = build_graph(jobs_fetcher=lambda plan: [], skill_extractor=fixture_extractor)
        config = {"configurable": {"thread_id": "ambiguous-request"}}
        result = graph.invoke(
            new_request_state(HiringRequest(role="Engineer", location="Texas")),
            config,
        )

        self.assertTrue(result["__interrupt__"])
        snapshot = graph.get_state(config)
        self.assertEqual(snapshot.values["clarification_questions"], [])
        self.assertEqual(snapshot.next, ("clarify_request",))
        interrupt_payload = result["__interrupt__"][0].value
        self.assertGreaterEqual(len(interrupt_payload["questions"]), 1)
        self.assertLessEqual(len(interrupt_payload["questions"]), 3)

        resumed = graph.invoke(
            Command(resume={"answers": ["Backend Engineer", "Austin", "2-5 years"]}),
            config,
        )
        self.assertEqual(resumed["clarification_answers"], [
            "Backend Engineer", "Austin", "2-5 years"
        ])
        self.assertEqual(resumed["role"], "Backend Engineer")
        self.assertEqual(resumed["search_plan"].where, "Austin, Texas")
        self.assertTrue(resumed["report"])
        self.assertEqual(graph.get_state(config).next, ())


    def test_search_broadening_stops_after_two_retries(self):
        fetch_calls = []

        def empty_fetcher(plan):
            fetch_calls.append(plan)
            return []

        graph = build_graph(jobs_fetcher=empty_fetcher, skill_extractor=fixture_extractor)
        config = {"configurable": {"thread_id": "retry-limit"}}
        result = graph.invoke(
            new_request_state(
                HiringRequest(role="Backend Engineer", location="Bangalore"),
            ),
            config,
        )
        self.assertEqual(result["retry_counter"].search_broaden, 2)
        self.assertEqual(len(result["job_postings"]), 0)
        self.assertEqual(result["report"].run_notes.broaden_attempts, 2)
        self.assertEqual(len(fetch_calls), 3)  # initial attempt plus two broadening retries
        self.assertTrue(result["insufficient_data"])
        self.assertTrue(result["report"].run_notes.limits_reached)

    def test_search_succeeds_after_broadening_and_rechecks_unique_relevant_count(self):
        requests = []

        def posting(identifier):
            return JobPosting(
                id=identifier, title="Backend Engineer", company="Acme",
                location="Bangalore", country="in",
            )

        def broadened_fetcher(plan):
            requests.append(plan)
            if len(requests) == 1:
                return [posting("job-1")]
            return [posting("job-2"), posting("job-3")]

        graph = build_graph(jobs_fetcher=broadened_fetcher, skill_extractor=fixture_extractor)
        state = new_request_state(
            HiringRequest(role="Backend Engineer", location="Bangalore")
        )
        state["search_min_postings"] = 3
        state["max_postings"] = 10
        result = graph.invoke(state, {"configurable": {"thread_id": "broadened-success"}})

        self.assertEqual(result["retry_counter"].search_broaden, 1)
        self.assertEqual(len(result["job_postings"]), 3)
        self.assertEqual(len(requests), 2)
        self.assertTrue(requests[1].query_or)
        self.assertEqual(requests[1].max_days_old, 60)
        self.assertFalse(result["insufficient_data"])

    def test_identical_search_signature_is_not_fetched_twice(self):
        fetch_calls = []

        def one_result(plan):
            fetch_calls.append(plan)
            return []

        graph = build_graph(jobs_fetcher=one_result, skill_extractor=fixture_extractor)
        state = new_request_state(HiringRequest(role="Backend Engineer", location="Bangalore"))
        result = graph.invoke(state, {"configurable": {"thread_id": "dedupe-search"}})
        self.assertEqual(len(fetch_calls), 3)
        self.assertEqual(len(result["search_history"]), 3)

    def test_graph_generates_validated_json_and_markdown_report(self):
        def sample_jobs(plan):
            return [
                JobPosting(
                    id=f"report-{i}", title="Backend Engineer", company="Acme",
                    location="Bangalore", created="2026-12-10",
                    salary_min=1200000 + i * 10000,
                    salary_max=1600000 + i * 10000,
                    salary_currency="INR", salary_period="annual",
                    description_snippet="Python PostgreSQL Kubernetes communication",
                    country="in",
                )
                for i in range(1, 4)
            ]

        def extractor(batch):
            return SkillBatchResponse(results=[
                PostingSkills(posting_id=item.id, skills=["Python", "Postgres", "PostgreSQL"])
                for item in batch
            ])

        graph = build_graph(jobs_fetcher=sample_jobs, skill_extractor=extractor)
        state = new_request_state(HiringRequest(role="Backend Engineer", location="Bangalore"))
        state["search_min_postings"] = 1
        result = graph.invoke(state, {"configurable": {"thread_id": "report-output"}})
        parsed = json.loads(result["report_json"])
        self.assertEqual(parsed["hiring_outlook"], "Competitive")
        self.assertEqual(parsed["recommendations"]["top_skills"][0], "PostgreSQL")
        self.assertEqual(parsed["run_notes"]["postings_analysed"], 3)
        self.assertIn("## Market insights", result["report_markdown"])
        self.assertEqual(result["analysis"].compensation.groups[0].usable_count, 3)

    def test_api_failure_returns_partial_empty_report_without_fabricated_postings(self):
        def failed_fetcher(plan):
            raise RuntimeError("synthetic API outage")

        graph = build_graph(jobs_fetcher=failed_fetcher, skill_extractor=fixture_extractor)
        state = new_request_state(HiringRequest(role="Data Analyst", location="Bangalore"))
        output = graph.invoke(state, {"configurable": {"thread_id": "api-error"}})
        self.assertEqual(output["job_postings"], [])
        self.assertEqual(output["analysis"].demand.relevant_postings, 0)
        self.assertEqual(output["report"].run_notes.postings_analysed, 0)
        self.assertTrue(output["report"].run_notes.errors)


if __name__ == "__main__":
    unittest.main()
