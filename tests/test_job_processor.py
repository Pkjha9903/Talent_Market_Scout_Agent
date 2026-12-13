import unittest

from models import JobPosting
from services.job_processor import (
    deduplicate_postings,
    normalize_posting,
    process_postings,
    title_variations,
)


def posting(identifier, *, title="Backend Engineer", company="Acme", location="Bangalore", url=None):
    return {
        "id": identifier,
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": location},
        "created": "2026-12-10T15:30:00Z",
        "salary_min": "100000",
        "salary_max": 140000,
        "redirect_url": url,
        "description": "Build backend services.",
        "country": "in",
    }


class JobProcessorTests(unittest.TestCase):
    def test_normalizes_fields_and_local_currency_without_inventing_period(self):
        normalized = normalize_posting(posting(None), country="in")
        self.assertIsInstance(normalized, JobPosting)
        self.assertTrue(normalized.id.startswith("fallback-"))
        self.assertEqual(normalized.salary_currency, "INR")
        self.assertIsNone(normalized.salary_period)
        self.assertEqual(normalized.created, "2026-12-10")
        self.assertEqual(normalized.company, "Acme")
        self.assertEqual(normalized.description_snippet, "Build backend services.")

    def test_deduplicates_by_stable_id_and_fallback_url_but_keeps_distinct_vacancies(self):
        data = [
            posting("stable-1"),
            posting("stable-1", company="Different duplicate"),
            posting(None, url="https://jobs.example/a"),
            posting(None, url="https://jobs.example/a"),
            posting(None, url="https://jobs.example/b"),
        ]
        unique = deduplicate_postings(data)
        self.assertEqual(len(unique), 3)

    def test_empty_and_irrelevant_postings_are_filtered(self):
        self.assertEqual(process_postings([], role="Backend Engineer", location="Bangalore"), [])
        data = [
            posting("relevant"),
            posting("wrong-role", title="Graphic Designer"),
            posting("wrong-place", location="Mumbai"),
            posting("no-place", location=None),
        ]
        result = process_postings(data, role="Backend Engineer", location="Bangalore", country="in")
        self.assertEqual([item.id for item in result], ["relevant"])

    def test_broadening_title_variants_are_stable(self):
        self.assertEqual(
            title_variations("Backend Engineer"),
            ["Back end Engineer", "Backend Developer"],
        )


if __name__ == "__main__":
    unittest.main()
