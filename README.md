# Talent Market Scout Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Pydantic v2](https://img.shields.io/badge/Validation-Pydantic%20v2-E92063)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)

A human-in-the-loop **LangGraph** agent that turns a hiring request (e.g. *"Data Analyst, Bangalore"*) into an evidence-backed **Talent Market Brief** covering live demand, salary benchmarks, canonicalized skills, and hiring outlook, delivered as **JSON** and **Markdown**.

## Architecture

```mermaid
flowchart TD
    S([Start]) --> I[intake]
    I -->|ambiguous| C[clarify<br/>interrupt: 1–3 questions]
    I -->|clear| D[draft_plan]
    C -->|Command resume| D
    D --> R{review_plan<br/>optional HITL}
    R --> F[plan_and_fetch<br/>Adzuna + dedupe]
    F -->|< 5 postings, retries left| F
    F -->|Send: 1 per 50 ads| A[analyze_batch]
    F -->|0 postings| W[write_brief]
    A --> W --> E([End])
```

1. **intake** – Extracts role, location, country, and currency (checks saved `InMemoryStore` preferences first) and flags ambiguity.
2. **clarify** – `interrupt()` with 1–3 questions; resumes on the same `thread_id` via `Command(resume=...)`.
3. **draft_plan → review_plan** – Builds the search plan (`title_variants`, `location`, `max_days_old`); optional approval gate with `--approve-plan`.
4. **plan_and_fetch** – Calls Adzuna via a LangChain `@tool`, dedupes, and broadens the search up to 2 retries (3 searches total) if fewer than 5 postings are found.
5. **analyze_batch → write_brief** – Fans out batches of 50 postings with `Send`, computes stats in Python, and writes a Pydantic-validated `MarketBrief`.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Orchestration | LangGraph (`StateGraph`, `interrupt`, `Send`, `InMemorySaver`, `InMemoryStore`) |
| LLM interface | LangChain (`@tool`, `with_structured_output`, retry, fallbacks) |
| Models | Gemini (default) / OpenAI |
| Validation | Pydantic v2 |
| Jobs data | Adzuna Jobs API |
| UI | Streamlit |
| Testing | pytest (offline, mocked) |

## Repository Structure

```text
talent-market-scout/
├── .env.example
├── requirements.txt
├── README.md
├── WRITEUP.md
├── app.py              # Streamlit UI with HITL pause/resume
├── run_cli.py          # CLI runner & sample generator
├── src/
│   ├── config.py       # Model factories, FX rates, thresholds
│   ├── state.py        # AgentState + Pydantic schemas
│   ├── tools.py        # Adzuna tool, dedupe, salary/skill normalization
│   ├── nodes.py        # Graph nodes, Send dispatcher, stats engine
│   └── graph.py        # Graph compilation (checkpointer + store)
├── tests/test_agent.py # Routing, math, HITL resume, batching
└── samples/
    ├── clear_run/      # "Data Analyst, Bangalore"
    └── ambiguous_run/  # "Engineer, Texas" (with Q&A log)
```

## Quickstart

```bash
git clone <your-repo-url> && cd talent-market-scout
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Fill in `.env` (Gemini key from [Google AI Studio](https://aistudio.google.com/apikey), Adzuna keys from [developer.adzuna.com](https://developer.adzuna.com/)):

```env
LLM_PROVIDER=google
GOOGLE_API_KEY=your_gemini_api_key
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
DEFAULT_COUNTRY=in
DEFAULT_CURRENCY=INR
```

Run:

```bash
pytest -q                                                    # offline tests, 0 API calls
python run_cli.py --query "Data Analyst, Bangalore"          # clear request
python run_cli.py --query "Engineer, Texas" --approve-plan   # ambiguous + plan approval
python run_cli.py --generate-samples                         # regenerate samples/
streamlit run app.py                                         # web UI
```

## Model Configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Primary model (2.0/2.5 Flash retired) |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Used on failure or rate limit |
| `OPENAI_MODEL` | `gpt-4o-mini` | When `LLM_PROVIDER=openai` (sunset: Jan 14, 2027) |

Override any of these in `.env`.

## Data Grounding & Methodology

Python computes every number; the LLM only extracts skills and drafts prose. Narrative sentences containing numbers not found in the computed facts are stripped or replaced. Each JSON brief includes source ad URLs and evidence IDs.

- **Pay stats:** Midpoint of `[salary_min, salary_max]` per posting; median and IQR (25th–75th percentile, inclusive method).
- **Predicted salaries:** Adzuna-predicted values (`salary_is_predicted == "1"`) are excluded from pay stats and the disclosure rate.
- **Annualization:** USD/GBP/EUR: `< 200` = hourly (×2,080), `< 25,000` = monthly (×12). INR: `< 2,000` hourly, `< 100,000` monthly. MXN/ZAR cutoffs live in `src/tools.py`.
- **Currency precedence:** requested in prompt → saved preference → country default. Conversion uses static rates in `src/config.py`.

## Confidence Rubric

| Tag | Supporting postings |
| --- | --- |
| High | 25+ |
| Medium | 8–24 |
| Low | < 8 |

Downgrade one tier when:

1. A finding covers **< 20%** of analyzed postings.
2. Compensation insights rest on **< 30%** salary disclosure.
3. Search had to drop the target city/state: capped at **Medium**.

## Key Engineering Decisions

- **Separate `draft_plan` / `review_plan` from `plan_and_fetch`:** resuming from an `interrupt()` never re-runs the planning LLM call or changes approved parameters.
- **`retry_count` counts broadening retries only:** 1 initial search + up to 2 retries = 3 rounds max.
- **Code-enforced guardrails:** the LLM proposes `title_variants`; location, country, and `max_days_old` are enforced in Python to prevent query drift.

## Known Limitations

- Adzuna returns truncated description snippets, so skill frequencies are lower bounds.
- Adzuna does not cover all openings (e.g. ATS-only postings).
- Postings show demand, not candidate supply; `Hiring Outlook` is an LLM synthesis.
- Relevance uses title-token matching; dedupe uses exact normalized `(title, company, location)`.
- Staffing agencies may appear among top employers.
- Checkpoints and preferences are in-memory and reset on restart; the Streamlit UI has no auth.
- Adzuna's developer tier has rate/daily quotas; review their terms for commercial use.

---

*Job listings powered by [Jobs by Adzuna](https://www.adzuna.co.uk).*