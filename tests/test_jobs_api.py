import unittest
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from models import SearchPlan
from tools.jobs_api import (
    JobsAPIAuthError,
    JobsSearchInput,
    fetch_job_postings,
    run_tool_calls,
    search_adzuna_jobs,
)


class JobsAPITests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            "os.environ",
            {
                "GEMINI_API_KEY": "test-gemini-key",
                "ADZUNA_APP_ID": "test-app-id",
                "ADZUNA_APP_KEY": "test-app-key",
                "ADZUNA_MAX_PAGES": "2",
                "ADZUNA_MAX_RETRIES": "0",
                "ADZUNA_MAX_CONCURRENCY": "2",
                "ADZUNA_RESULTS_PER_PAGE": "10",
                "ADZUNA_MAX_POSTINGS": "20",
                "SEARCH_TARGET_POSTINGS": "10",
                "SEARCH_MIN_POSTINGS": "5",
                "ADZUNA_BACKOFF_BASE_SECONDS": "0.01",
                "ADZUNA_TIMEOUT_SECONDS": "1",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_fetch_uses_official_endpoint_params_normalizes_and_deduplicates(self):
        plan = SearchPlan(
            titles=["Backend Engineer"], country="gb", where="London",
            max_days_old=14, target_count=10, query="Backend Engineer",
        )
        responses = [
            httpx.Response(200, json={"count": 2, "results": [
                {
                    "id": "42", "title": "Backend Engineer", "created": "2026-12-10T12:00:00Z",
                    "company": {"display_name": "Example Co"},
                    "location": {"display_name": "London"},
                    "salary_min": 60000, "salary_max": 80000,
                    "contract_type": "permanent", "contract_time": "full_time",
                    "redirect_url": "https://adzuna.example/jobs/42", "description": "Python role",
                },
                {"id": "missing-title"},
            ]}, request=httpx.Request("GET", "https://api.adzuna.com")),
            httpx.Response(200, json={"results": [
                {"id": "42", "title": "Duplicate"},
                {"id": "43", "title": "Engineer", "company": {}, "location": {}},
            ]}, request=httpx.Request("GET", "https://api.adzuna.com")),
        ]
        with patch("tools.jobs_api.httpx.get", side_effect=responses) as get:
            postings = fetch_job_postings(plan)

        self.assertEqual([item.id for item in postings], ["42", "43"])
        self.assertEqual(postings[0].company, "Example Co")
        self.assertEqual(postings[0].salary_min, 60000)
        self.assertEqual(postings[0].salary_currency, "GBP")
        self.assertEqual(postings[0].url, "https://adzuna.example/jobs/42")
        self.assertIsNone(postings[1].salary_min)
        first_url = get.call_args_list[0].args[0]
        first_params = get.call_args_list[0].kwargs["params"]
        self.assertIn("/jobs/gb/search/", first_url)
        self.assertEqual(first_params["what"], "Backend Engineer")
        self.assertEqual(first_params["where"], "London")
        self.assertEqual(first_params["max_days_old"], 14)
        self.assertEqual(first_params["content-type"], "application/json")

    def test_invalid_credentials_fail_without_retry(self):
        response = httpx.Response(
            401, request=httpx.Request("GET", "https://api.adzuna.com")
        )
        with patch("tools.jobs_api.httpx.get", return_value=response) as get:
            with self.assertRaises(JobsAPIAuthError):
                fetch_job_postings(SearchPlan(
                    titles=["Engineer"], country="us", where="Texas",
                    max_days_old=30, target_count=10, query="Engineer",
                ))
        self.assertEqual(get.call_count, 1)

    def test_rate_limit_retries_then_accepts_empty_results(self):
        limited = httpx.Response(
            429,
            headers={"Retry-After": "0"},
            request=httpx.Request("GET", "https://api.adzuna.com"),
        )
        okay = httpx.Response(
            200,
            json={"count": 0, "results": []},
            request=httpx.Request("GET", "https://api.adzuna.com"),
        )
        with patch.dict("os.environ", {"ADZUNA_MAX_RETRIES": "1"}):
            with patch("tools.jobs_api.httpx.get", side_effect=[limited, okay]) as get:
                postings = fetch_job_postings(SearchPlan(
                    titles=["Engineer"], country="us", where="Austin",
                    max_days_old=30, target_count=10, query="Engineer",
                ))
        self.assertEqual(postings, [])
        self.assertEqual(get.call_count, 2)

    def test_model_tool_call_arguments_reach_structured_tool(self):
        args = {"title": "Engineer", "location": "Austin", "country": "us"}
        model = MagicMock()
        model.bind_tools.return_value = model
        model.invoke.return_value = AIMessage(
            content="",
            tool_calls=[{
                "name": "search_adzuna_jobs",
                "args": args,
                "id": "call-1",
                "type": "tool_call",
            }],
        )
        normalized = [{
            "id": "a1", "title": "Engineer", "country": "us",
            "salary_min": None, "salary_max": None,
        }]
        fake_tool = MagicMock()
        fake_tool.name = "search_adzuna_jobs"
        fake_tool.invoke.return_value = normalized
        with patch("tools.jobs_api.search_adzuna_jobs", fake_tool):
            postings = run_tool_calls(model, "Search Engineer jobs in Austin, US")

        model.bind_tools.assert_called_once()
        fake_tool.invoke.assert_called_once_with(args)
        self.assertEqual(postings[0].id, "a1")

    def test_tool_call_uses_llm_generated_broadened_plan_arguments(self):
        model = MagicMock()
        model.bind_tools.return_value = model
        model.invoke.return_value = AIMessage(
            content="",
            tool_calls=[{
                "name": "search_adzuna_jobs",
                "args": {"title": "Engineer", "location": "Texas", "country": "us"},
                "id": "call-broadened",
                "type": "tool_call",
            }],
        )
        fake_tool = MagicMock()
        fake_tool.name = "search_adzuna_jobs"
        fake_tool.invoke.return_value = []
        expected = {
            "title": "Backend Engineer",
            "location": "Austin, Texas",
            "country": "us",
            "max_days_old": 60,
            "title_variants": ["Back End Engineer", "Backend Developer"],
            "target_count": 12,
        }
        with patch("tools.jobs_api.search_adzuna_jobs", fake_tool):
            result = run_tool_calls(
                model,
                "Broaden and search with the new plan",
                target_count=12,
                argument_overrides=expected,
            )
        self.assertEqual(result, [])
        fake_tool.invoke.assert_called_once_with(expected)

    def test_tool_schema_rejects_missing_required_search_fields(self):
        with self.assertRaises(ValidationError):
            JobsSearchInput.model_validate({"title": "Engineer"})

    def test_model_tool_call_missing_location_is_not_executed(self):
        model = MagicMock()
        model.bind_tools.return_value = model
        model.invoke.return_value = AIMessage(
            content="",
            tool_calls=[{
                "name": "search_adzuna_jobs",
                "args": {"title": "Engineer", "country": "us"},
                "id": "call-missing-location",
                "type": "tool_call",
            }],
        )
        fake_tool = MagicMock()
        fake_tool.name = "search_adzuna_jobs"
        with patch("tools.jobs_api.search_adzuna_jobs", fake_tool):
            self.assertEqual(run_tool_calls(model, "Search jobs"), [])
        fake_tool.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
