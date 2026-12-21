"""Tests for the Groq code with a fake client: no network and no API key."""

from types import SimpleNamespace

import httpx
import pytest
from groq import RateLimitError

import config
from eval.groq_baseline import run_baseline, start_predictions
from pricer import groq_price
from pricer.groq_price import ask_groq

ITEMS = [{"title": f"Item {i}", "prompt": "Price: $", "price": 10.0} for i in range(5)]


def rate_limit_error(retry_after):
    headers = {"retry-after": retry_after} if retry_after else {}
    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(429, headers=headers, request=request)
    return RateLimitError("rate limited", response=response, body=None)


class FakeClient:
    """Gives back the prepared answers one by one; an exception is raised."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Record the waiting times instead of really sleeping."""
    seconds = []
    monkeypatch.setattr(groq_price.time, "sleep", seconds.append)
    return seconds


def test_retry_uses_the_retry_after_header(waits):
    client = FakeClient([rate_limit_error("3"), "45"])
    assert ask_groq(client, "model", "prompt") == "45"
    assert waits == [3.0]


def test_gives_up_after_two_retries(waits):
    client = FakeClient([rate_limit_error(None)] * 3)
    assert ask_groq(client, "model", "prompt") is None
    assert client.calls == 3
    assert waits == [10, 10]


def test_does_not_wait_for_the_daily_limit(waits):
    client = FakeClient([rate_limit_error("5000")])
    assert ask_groq(client, "model", "prompt") is None
    assert waits == []


def test_baseline_stops_at_the_limit_and_continues_later():
    predictions = start_predictions(ITEMS, None)
    first_day = FakeClient(["12", "no idea"] + [rate_limit_error("5000")] * 3)
    run_baseline(first_day, ITEMS, predictions, save=lambda: None)
    assert [p["prediction"] for p in predictions] == [12.0, None, None, None, None]

    old_results = {"model_id": config.GROQ_MODEL, "predictions": predictions}
    predictions = start_predictions(ITEMS, old_results)
    second_day = FakeClient(["7", "8", "9"])  # "no idea" was an answer, so it is not asked again
    run_baseline(second_day, ITEMS, predictions, save=lambda: None)
    assert [p["prediction"] for p in predictions] == [12.0, None, 7.0, 8.0, 9.0]


def test_answers_of_another_model_are_not_reused():
    old_results = {"model_id": "another-model", "predictions": [{"raw_answer": "1"}] * 5}
    predictions = start_predictions(ITEMS, old_results)
    assert all(p["raw_answer"] is None for p in predictions)
