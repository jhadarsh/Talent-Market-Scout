"""The real Adzuna tool against faked HTTP responses."""
import json

import pytest
import requests

from src import tools


class Response:
    def __init__(self, status, body=None):
        self.status_code, self.headers, self._body = status, {}, body or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError("secret-url")


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(tools.time, "sleep", lambda _: None)
    tools._recent_calls.clear()


def call(monkeypatch, fake):
    monkeypatch.setattr(tools.requests, "get", fake)
    return json.loads(tools.search_adzuna_jobs.invoke({"what": "analyst", "where": "Pune"}))


def test_rate_limit_then_success(monkeypatch):
    replies = [Response(429), Response(200, {"count": 1, "results": [
        {"id": 1, "title": "<strong>Analyst</strong>", "salary_is_predicted": "1"}]})]
    result = call(monkeypatch, lambda *a, **k: replies.pop(0))
    assert result["postings"][0]["title"] == "Analyst"
    assert result["postings"][0]["salary_is_predicted"] is True


@pytest.mark.parametrize("status,error", [(429, "rate_limited"), (401, "auth_failed"), (500, "HTTPError")])
def test_http_errors_are_returned_not_raised(monkeypatch, status, error):
    assert call(monkeypatch, lambda *a, **k: Response(status))["error"] == error


def test_timeout(monkeypatch):
    def boom(*a, **k):
        raise requests.Timeout()

    assert call(monkeypatch, boom)["error"] == "timeout"
