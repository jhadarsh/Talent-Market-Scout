"""Adzuna tool and the pure, testable helpers (dedupe, salary, skills)."""
from __future__ import annotations

import html
import json
import re
import statistics
import time
from collections import deque
from typing import Iterable, Optional

import requests
from langchain_core.tools import tool

from src import config

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
_recent_calls: deque[float] = deque()

SKILL_ALIASES = {
    "PostgreSQL": ["postgres", "postgresql", "postgre sql"],
    "JavaScript": ["js", "javascript", "java script", "ecmascript"],
    "TypeScript": ["ts", "typescript"],
    "Kubernetes": ["k8s", "kubernetes"],
    "AWS": ["aws", "amazon web services"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Azure": ["azure", "microsoft azure"],
    "Python": ["python", "python3"],
    "SQL": ["sql"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["powerbi", "power bi", "microsoft power bi"],
    "Tableau": ["tableau"],
    "Node.js": ["node", "nodejs", "node js", "node.js"],
    "React": ["react", "reactjs", "react.js"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
    ".NET": [".net", "dotnet", "dot net"],
    "Docker": ["docker"],
    "Machine Learning": ["machine learning", "ml"],
    "Go": ["golang"],
    "CI/CD": ["ci/cd", "cicd", "ci cd"],
}
_ALIAS_LOOKUP = {alias: name for name, aliases in SKILL_ALIASES.items() for alias in aliases}
_SENIORITY = {"senior", "sr", "junior", "jr", "lead", "mid", "level", "entry", "principal", "staff", "intern"}


def canonicalize_skill(skill: str) -> str:
    """Merge spelling variants into one display name."""
    cleaned = re.sub(r"\s+", " ", skill.strip().strip(",;:"))
    key = cleaned.lower().rstrip(".")
    if key in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[key]
    return cleaned.title() if cleaned.islower() else cleaned


def keyword_skills(text: str) -> list[str]:
    """Fallback extraction used only when the LLM fails for a batch."""
    lower = f" {text.lower()} "
    found = []
    for name, aliases in SKILL_ALIASES.items():
        if any(re.search(rf"(?<![\w+#.]){re.escape(a)}(?![\w+#])", lower)
               for a in aliases if len(a) > 2 or a in ("c#",)):
            found.append(name)
    return found


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9+#]+", " ", (text or "").lower()).strip()


def deduplicate_postings(postings: Iterable[dict]) -> list[dict]:
    """Drop repeats of (title, company, location), keeping the first seen."""
    seen: set[tuple] = set()
    unique = []
    for p in postings:
        key = (_norm(p.get("title", "")), _norm(p.get("company", "")), _norm(p.get("location", "")))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def is_relevant(title: str, variants: list[str]) -> bool:
    """True if the title contains every non-seniority word (by stem) of one variant."""
    words = [w[:5] for w in _norm(title).split()]
    for variant in variants:
        stems = [w[:5] for w in _norm(variant).split() if w not in _SENIORITY]
        if stems and all(any(w.startswith(s) for w in words) for s in stems):
            return True
    return False


def normalize_annual_salary(value: Optional[float], currency: str = "USD") -> Optional[float]:
    """Convert an hourly, monthly or annual figure to annual.

    Cut-offs depend on the currency's magnitude: hourly below 200 (INR 2,000),
    monthly below 25,000 (INR 100,000), otherwise already annual.
    """
    if value is None or value <= 0:
        return None
    hourly_max, monthly_max = {
        "INR": (2_000, 100_000), "MXN": (500, 100_000), "ZAR": (1_000, 100_000),
    }.get(currency.upper(), (200, 25_000))
    if value < hourly_max:
        return float(value) * 2080
    if value < monthly_max:
        return float(value) * 12
    return float(value)


def convert_currency(amount: float, source: str, target: str) -> float:
    rates = config.FX_PER_USD
    if source == target or source not in rates or target not in rates:
        return amount
    return amount / rates[source] * rates[target]


def posting_salary(posting: dict, target_currency: str) -> Optional[float]:
    """Employer-disclosed annual midpoint in the target currency, else None."""
    if posting.get("salary_is_predicted"):
        return None  # Adzuna's estimate is not a disclosed salary
    source = config.COUNTRY_CURRENCY.get(posting.get("country", ""), target_currency)
    values = [normalize_annual_salary(posting.get(k), source) for k in ("salary_min", "salary_max")]
    values = [v for v in values if v]
    if not values:
        return None
    return convert_currency(sum(values) / len(values), source, target_currency)


def compute_salary_stats(values: list[Optional[float]]) -> dict:
    """Median and middle 50% over disclosed values; `values` has one entry per posting."""
    known = sorted(v for v in values if v is not None)
    stats = {
        "total": len(values), "disclosed": len(known),
        "disclosed_pct": round(100 * len(known) / len(values), 1) if values else 0.0,
        "median": None, "p25": None, "p75": None,
    }
    if known:
        if len(known) == 1:
            p25 = median = p75 = known[0]
        else:
            p25, median, p75 = statistics.quantiles(known, n=4, method="inclusive")
        stats.update(median=round(median), p25=round(p25), p75=round(p75))
    return stats


def _clean(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def _parse(item: dict, country: str) -> dict:
    return {
        "id": str(item.get("id", "")),
        "title": _clean(item.get("title", "")),
        "company": _clean((item.get("company") or {}).get("display_name", "")) or "Unknown",
        "location": (item.get("location") or {}).get("display_name", ""),
        "created": item.get("created", ""),
        "description": _clean(item.get("description", ""))[:600],
        "salary_min": item.get("salary_min"),
        "salary_max": item.get("salary_max"),
        "salary_is_predicted": str(item.get("salary_is_predicted", "0")) == "1",
        "url": item.get("redirect_url", ""),
        "country": country,
    }


def _throttle(limit: int = 25, window: float = 60.0) -> None:
    """Stay inside Adzuna's default 25 requests per minute."""
    now = time.monotonic()
    while _recent_calls and now - _recent_calls[0] > window:
        _recent_calls.popleft()
    if len(_recent_calls) >= limit:
        time.sleep(window - (now - _recent_calls[0]))
    _recent_calls.append(time.monotonic())


def _result(postings: list, total: int = 0, error: str = "") -> str:
    return json.dumps({"postings": postings, "total_available": total, "error": error})


@tool
def search_adzuna_jobs(what: str, where: str, country: str = "in", max_days_old: int = 30,
                       results_per_page: int = 50, page: int = 1) -> str:
    """Search live job ads on Adzuna.

    Args:
        what: job title keywords, e.g. "data analyst".
        where: city or region; empty string searches the whole country.
        country: two-letter Adzuna country code (in, us, gb, ...).
        max_days_old: only ads posted within this many days.
        results_per_page: 1-50.
        page: 1-based page number.
    """
    app_id, app_key = config.env("ADZUNA_APP_ID"), config.env("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return _result([], error="missing_credentials")
    params = {
        "app_id": app_id, "app_key": app_key, "what": what,
        "max_days_old": max_days_old, "results_per_page": min(max(results_per_page, 1), 50),
    }
    if where:
        params["where"] = where
    url = BASE_URL.format(country=country.lower(), page=max(page, 1))
    error = "unknown_error"
    for attempt in range(3):
        _throttle()
        try:
            response = requests.get(url, params=params, timeout=12)
            if response.status_code == 429:
                error = "rate_limited"
                retry_after = response.headers.get("Retry-After", "")
                time.sleep(min(float(retry_after) if retry_after.isdigit() else 5 * (attempt + 1), 30))
                continue
            if response.status_code in (401, 403):
                return _result([], error="auth_failed")
            response.raise_for_status()
            data = response.json()
            return _result([_parse(i, country.lower()) for i in data.get("results", [])],
                           int(data.get("count", 0)))
        except requests.Timeout:
            error = "timeout"
        except (requests.RequestException, ValueError) as exc:
            error = type(exc).__name__  # never include str(exc): the URL holds the API key
        time.sleep(1 + attempt)
    return _result([], error=error)
