"""Tests for Metaculus API client pagination bug guard, payload schemas, and question extraction."""

import pytest

from flucast.metaculus.client import (
    MetaculusClient,
    build_forecast_payload,
    extract_open_questions,
)


def test_empty_page_pagination_guard():
    calls = []

    class DummyClient(MetaculusClient):
        def _request_json(self, method, url, payload=None, require_auth=False):
            calls.append(url)
            if len(calls) == 1:
                return {
                    "results": [{"id": 100, "title": "Q1"}],
                    "next": "https://example.com/api/posts/?offset=100",
                }
            # Simulate Metaculus returning empty results while still returning a next URL
            return {
                "results": [],
                "next": "https://example.com/api/posts/?offset=200",
            }

    client = DummyClient(min_interval_seconds=0.0)
    posts = client.fetch_tournament_posts("flucasting-2026")
    assert len(posts) == 1
    assert len(calls) == 2


def test_extract_open_questions_filters_notebooks_and_resolved():
    posts = [
        {"id": 1, "title": "Intro", "notebook": {"markdown": "hi"}},
        {"id": 2, "title": "Resolved", "question": {"id": 20, "status": "resolved", "type": "multiple_choice"}},
        {
            "id": 3,
            "title": "Group",
            "nr_forecasters": 99,
            "group_of_questions": {
                "resolution_criteria": "NHSN",
                "questions": [
                    {"id": 30, "label": "United States", "status": "open", "type": "date", "scaling": {}},
                    {"id": 31, "label": "Virginia", "status": "open", "type": "date", "scaling": {}},
                    {"id": 32, "label": "Closed", "status": "closed", "type": "date", "scaling": {}},
                ],
            },
        },
    ]
    qs = extract_open_questions(posts, tournament_slug="flucasting-2026")
    assert [q.question_id for q in qs] == [30, 31]
    assert qs[0].resolution_criteria == "NHSN"
    assert qs[1].label == "Virginia"


def test_build_forecast_payload_validation():
    assert build_forecast_payload("binary", probability_yes=0.42) == {"probability_yes": 0.42}
    with pytest.raises(ValueError):
        build_forecast_payload("binary", probability_yes=1.0)
    assert build_forecast_payload("multiple_choice", probability_yes_per_category={"A": 0.6, "B": 0.4}) == {
        "probability_yes_per_category": {"A": 0.6, "B": 0.4}
    }
    with pytest.raises(ValueError):
        build_forecast_payload("multiple_choice", probability_yes_per_category={"A": 0.5, "B": 0.2})
    assert build_forecast_payload("discrete", continuous_cdf=[0.1, 0.9]) == {"continuous_cdf": [0.1, 0.9]}
    assert build_forecast_payload("date", continuous_cdf=[0.1, 0.9]) == {"continuous_cdf": [0.1, 0.9]}
