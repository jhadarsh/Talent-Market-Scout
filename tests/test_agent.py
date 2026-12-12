"""Offline tests: no network, no API keys."""

import pytest
from langgraph.types import Command, Send

from src import config, nodes, offline, tools
from src.graph import build_graph, pending_interrupt, run_config


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    offline.install(monkeypatch.setattr)
    monkeypatch.setattr(config, "MAX_API_CALLS_PER_RUN", 12)


@pytest.mark.parametrize("value,currency,expected", [
    (50, "USD", 104_000), (5_000, "USD", 60_000), (90_000, "USD", 90_000),
    (500, "INR", 1_040_000), (50_000, "INR", 600_000), (900_000, "INR", 900_000),
    (None, "USD", None), (0, "USD", None)])
def test_salary_normalisation(value, currency, expected):
    assert tools.normalize_annual_salary(value, currency) == expected


def test_salary_stats_and_predicted_salaries():
    stats = tools.compute_salary_stats([10, 20, 30, 40, 50, None])
    assert (stats["p25"], stats["median"], stats["p75"], stats["disclosed_pct"]) == (20, 30, 40, 83.3)
    assert tools.compute_salary_stats([])["median"] is None
    predicted = {"salary_min": 100_000, "salary_is_predicted": True, "country": "us"}
    assert tools.posting_salary(predicted, "USD") is None


@pytest.mark.parametrize("raw,expected", [
    ("Postgres", "PostgreSQL"), ("postgresql", "PostgreSQL"), ("JS", "JavaScript"), ("K8s", "Kubernetes")])
def test_skill_canonicalisation(raw, expected):
    assert tools.canonicalize_skill(raw) == expected


def test_deduplication_and_relevance():
    a = {"title": "Data Analyst", "company": "Acme", "location": "Bangalore"}
    b = {"title": "data analyst ", "company": "ACME", "location": "Bangalore"}
    assert len(tools.deduplicate_postings([a, b])) == 1
    assert tools.is_relevant("Senior Data Analytics Lead", ["Data Analyst"])
    assert not tools.is_relevant("Data Engineer", ["Data Analyst"])


def test_clarify_routing():
    assert nodes.should_clarify({"is_ambiguous": True}) == "clarify"
    assert nodes.should_clarify({"is_ambiguous": False}) == "draft_plan"


def test_retry_cap_and_batching():
    few = {"postings": [], "retry_count": 1}
    assert nodes.dispatch_after_fetch(few) == "plan_and_fetch"
    assert nodes.dispatch_after_fetch({**few, "retry_count": 2}) == "write_brief"
    assert nodes.dispatch_after_fetch({**few, "api_errors": ["auth_failed"]}) == "write_brief"
    sends = nodes.dispatch_after_fetch({"postings": [{}] * 230, "retry_count": 0})
    assert all(isinstance(s, Send) for s in sends)
    assert [len(s.arg["batch"]) for s in sends] == [50, 50, 50, 50, 30]


def test_broadening_drops_location_on_second_retry():
    plan = {"title_variants": ["Data Analyst"], "location": "Mysuru", "max_days_old": 30}
    first, _ = nodes.broaden_plan(plan, 1)
    second, _ = nodes.broaden_plan(first, 2)
    assert first["location"] == "Mysuru" and second["location"] == "" and second["max_days_old"] == 90


def test_interrupt_and_resume_on_same_thread():
    graph, cfg = build_graph(), run_config("t1")
    graph.invoke({"request": "Engineer, Texas"}, cfg)
    payload = pending_interrupt(graph, cfg)
    assert payload["type"] == "clarification" and 1 <= len(payload["questions"]) <= 3
    assert graph.get_state(cfg).next == ("clarify",)
    result = graph.invoke(Command(resume="Software, Austin"), cfg)
    assert result["role"] == "Software Engineer" and result["location"] == "Austin"
    assert result["currency"] == "USD"
    assert result["final_brief_json"]["run_notes"]["answers_given"] == "Software, Austin"


def test_clear_request_runs_straight_through_with_traceable_numbers():
    graph, cfg = build_graph(), run_config("t2")
    result = graph.invoke({"request": "Data Analyst, Bangalore"}, cfg)
    brief = result["final_brief_json"]
    assert pending_interrupt(graph, cfg) is None
    assert brief["market"]["postings_analysed"] == 40
    assert brief["hiring_outlook"] in {"Favourable", "Competitive", "Hard to fill"}
    assert all(i["supporting_postings"] <= 40 for i in brief["insights"])


def test_plan_review_pause_accepts_edits():
    graph, cfg = build_graph(), run_config("t3")
    graph.invoke({"request": "Data Analyst, Bangalore", "approve_plan": True}, cfg)
    assert pending_interrupt(graph, cfg)["type"] == "plan_review"
    result = graph.invoke(Command(resume={"location": "Pune"}), cfg)
    assert result["plan"]["location"] == "Pune"


def test_preference_persists_across_threads():
    graph = build_graph()
    graph.invoke({"request": "Data Analyst, Bangalore", "pref_currency": "USD"}, run_config("a", "u1"))
    second = graph.invoke({"request": "Data Analyst, Bangalore"}, run_config("b", "u1"))
    assert second["currency"] == "USD"


def test_empty_results_retry_twice_then_finish(monkeypatch):
    monkeypatch.setattr(offline, "fake_postings", lambda *a, **k: [])
    result = build_graph().invoke({"request": "Data Analyst, Nowhere"}, run_config("t4"))
    notes = result["final_brief_json"]["run_notes"]
    assert result["fetch_attempts"] == 3 and notes["retries"] == 2
    assert any("directional" in line for line in notes["search_log"])


def test_llm_failure_does_not_crash(monkeypatch):
    class Broken:
        def __init__(self, *_):
            pass

        def invoke(self, *_):
            raise RuntimeError("model down")

    monkeypatch.setattr(nodes, "structured_llm", Broken)
    monkeypatch.setattr(nodes, "tool_llm", lambda _: Broken())
    result = build_graph().invoke({"request": "Data Analyst, Bangalore"}, run_config("t5"))
    assert result["final_brief_json"]["market"]["postings_analysed"] == 40


def test_unsupported_numbers_are_rejected():
    assert nodes.numbers_supported("40 postings", "40 unique postings")
    assert not nodes.numbers_supported("demand grew 25%", "40 unique postings")
