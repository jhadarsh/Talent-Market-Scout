"""Typed graph state and every structured-output schema."""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class ClarificationCheck(BaseModel):
    """Parsed hiring request plus an ambiguity verdict."""

    role: str = Field("", description="Job title being hired, without location")
    location: str = Field("", description="City or region; empty if country-wide")
    country_code: str = Field("", description="ISO 3166 alpha-2, lower case")
    currency: str = Field("", description="ISO 4217 code ONLY if the user asked for one")
    seniority: str = ""
    work_mode: str = Field("", description="remote, hybrid, on-site or empty")
    is_ambiguous: bool = False
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-4 job titles to search")
    location: str = Field("", description="Location filter; empty means the whole country")
    country_code: str = "in"
    max_days_old: int = Field(30, ge=1, le=180)
    target_postings: int = Field(250, ge=5, le=600)


class JobPosting(BaseModel):
    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    created: str = ""
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    url: str = ""
    country: str = "in"


class PostingSkills(BaseModel):
    ref: int = Field(description="The posting's reference number")
    skills: list[str] = Field(default_factory=list, description="Skills stated in that posting")


class BatchAnalysisResult(BaseModel):
    postings: list[PostingSkills] = Field(default_factory=list)


class Insight(BaseModel):
    evidence_key: str = Field(description="Key of the fact this insight rests on")
    finding: str
    confidence: Confidence = "Low"
    supporting_postings: int = 0
    evidence_ids: list[str] = Field(default_factory=list)


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str = ""
    top_skills: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    summary: str = Field(description="2-3 sentences")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line")


class AgentState(TypedDict, total=False):
    # Input
    request: str                 # raw hiring request
    approve_plan: bool           # enable the optional second pause
    pref_currency: str           # preference to remember (optional)
    pref_country: str            # preference to remember (optional)
    # Parsed intake
    role: str
    location: str
    country_code: str
    currency: str                # single reporting currency
    seniority: str
    work_mode: str
    # Human-in-the-loop
    is_ambiguous: bool
    clarifying_questions: list[str]
    clarifying_answers: str
    # Search
    plan: dict                   # current SearchPlan
    postings: list[dict]         # unique, relevant postings (overwritten each fetch)
    total_available: int         # matching ads reported by Adzuna
    total_fetched: Annotated[int, operator.add]
    api_calls: Annotated[int, operator.add]
    api_errors: Annotated[list[str], operator.add]
    fetch_attempts: int
    retry_count: int             # number of broadened retries (max 2)
    # Analysis and output
    batch_results: Annotated[list[dict], operator.add]  # one per parallel batch
    run_logs: Annotated[list[str], operator.add]        # broadening steps, warnings
    assumptions: Annotated[list[str], operator.add]
    final_brief_json: dict
    final_brief_md: str
