"""Deterministic stand-ins for the LLM and Adzuna, for tests and offline demos only.

Everything produced here is SYNTHETIC and must never be presented as market data.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from src import nodes, tools
from src.state import (BatchAnalysisResult, ClarificationCheck, Insight, MarketBrief,
                       PostingSkills, Recommendations, SearchPlan)

BANNER = "SYNTHETIC OFFLINE FIXTURE: not real job data. Regenerate with API keys before submitting."


class FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        text = messages[-1].content
        if self.schema is ClarificationCheck:
            if "Answers:" in text:
                return ClarificationCheck(role="Software Engineer", location="Austin", country_code="us",
                                          seniority="mid")
            request = re.search(r"Request: (.*)", text).group(1)
            role, _, place = (p.strip() for p in request.partition(","))
            vague = role.lower() == "engineer"
            return ClarificationCheck(
                role=role, location=place, country_code="us" if place in ("Texas", "Austin") else "in",
                is_ambiguous=vague, questions=[
                    "Which engineering discipline (software, civil, mechanical)?",
                    "What seniority level?", "A specific city, or all of Texas?"] if vague else [])
        if self.schema is SearchPlan:
            return SearchPlan(title_variants=[json.loads(text)["role"]])
        if self.schema is BatchAnalysisResult:
            return BatchAnalysisResult(postings=[
                PostingSkills(ref=int(n), skills=tools.keyword_skills(body))
                for n, body in re.findall(r"^\[(\d+)\] (.*)$", text, re.M)])
        facts = json.loads(text)
        return MarketBrief(
            summary=f"Synthetic demonstration for {facts['role']} in {facts['location']}.",
            insights=[Insight(evidence_key=k, finding=v) for k, v in facts["evidence"].items()],
            recommendations=Recommendations(suggested_title=facts["role"]),
            hiring_outlook="Competitive", outlook_reason="Offline demonstration value only.")


class FakeToolModel:
    def invoke(self, messages):
        plan = json.loads(messages[-1].content)
        return AIMessage(content="", tool_calls=[
            {"name": "search_adzuna_jobs", "args": {"what": t, "where": plan["location"]}, "id": str(i)}
            for i, t in enumerate(plan["title_variants"])])


def fake_postings(what: str, where: str, country: str, count: int, offset: int = 0) -> list[dict]:
    skills = ["SQL, Excel, Power BI", "SQL, Python, Tableau", "Python, Postgres, AWS", "JS, React, K8s"]
    base = 600_000 if country == "in" else 90_000
    now = datetime.now(timezone.utc).isoformat()
    return [{"id": f"synthetic-{i}", "title": what.title(), "company": f"Sample Employer {i % 7}",
             "location": f"{where or country} area {i}", "created": now,
             "description": f"Requires {skills[i % 4]}.",
             "salary_min": base + i * 1000 if i % 3 else None,
             "salary_max": base * 1.3 + i * 1000 if i % 3 else None,
             "salary_is_predicted": False, "url": "", "country": country}
            for i in range(offset, offset + count)]


@tool("search_adzuna_jobs")
def fake_search(what: str, where: str, country: str = "in", max_days_old: int = 30,
                results_per_page: int = 50, page: int = 1) -> str:
    """Synthetic search used offline."""
    rows = fake_postings(what, where, country, 40) if page == 1 else []
    return json.dumps({"postings": rows, "total_available": len(rows), "error": ""})


def install(setter=setattr) -> None:
    """Patch the node module. Tests pass monkeypatch.setattr so it is undone."""
    setter(nodes, "structured_llm", FakeStructured)
    setter(nodes, "tool_llm", lambda _tools: FakeToolModel())
    setter(tools, "search_adzuna_jobs", fake_search)
