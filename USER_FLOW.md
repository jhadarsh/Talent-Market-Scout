# End-to-End User Flows & Execution Scenarios

This document details how the **Talent Market Scout Agent** routes requests across its LangGraph state machine, handles human-in-the-loop (HITL) interruptions, recovers from sparse or high-volume job data, and delivers grounded briefs.

---

## Scenario Summary

| Flow | Scenario | Example Trigger | Key Graph Path | Expected Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **A** | Clear Request | `"Data Analyst, Bangalore"` | `intake` $\rightarrow$ `draft_plan` $\rightarrow$ `plan_and_fetch` $\rightarrow$ `analyze_batch` $\rightarrow$ `write_brief` | Direct execution with zero interruptions |
| **B** | Ambiguous Request | `"Engineer, Texas"` | `intake` $\rightarrow$ `clarify` (**`interrupt()`**) $\rightarrow$ **`Command(resume=...)`** $\rightarrow$ `draft_plan` $\rightarrow$ `write_brief` | Pauses for 1–3 questions, resumes on same `thread_id`, logs Q&A in `run_notes` |
| **C** | Sparse Market / Retries | Niche role or small town | `plan_and_fetch` $\rightarrow$ Retry 1 (60d + broader title) $\rightarrow$ Retry 2 (90d + country-wide) $\rightarrow$ `write_brief` | Graceful broadening (max 2 retries); confidence capped at `Medium` if city dropped |
| **D** | High-Volume (`>200` Ads) | `"Software Engineer, UK"` | `plan_and_fetch` (paginated) $\rightarrow$ `Send` API fan-out (50 ads/batch) $\rightarrow$ `write_brief` | Concurrent map-reduce processing within LLM context limits |

---

## Flow A: Clear Hiring Request (Happy Path)

**Trigger:** `"Data Analyst, Bangalore"`

1. **Intake (`intake`):** Parses role (`Data Analyst`), location (`Bangalore`), country (`in`), and currency (`INR`, respecting `InMemoryStore` user preferences if set). Marks `is_clear = True`.
2. **Search Planning (`draft_plan`):** Generates normalized title variants (e.g., `["Data Analyst", "Business Data Analyst"]`), enforces location (`Bangalore`) and default recency window (`30` days), and skips `review_plan` unless `--approve-plan` is enabled.
3. **Tool-Driven Fetch (`plan_and_fetch`):** Invokes the Adzuna `@tool`, filters for title relevance, and deduplicates postings on `(normalized_title, normalized_company, normalized_location)`.
4. **Parallel Analysis (`analyze_batch`):** Fans out batches of 50 postings via LangGraph's `Send` API to extract canonicalized skills (merging `"Postgres"` $\rightarrow$ `"PostgreSQL"`), employer frequency, and posting recency.
5. **Grounded Synthesis (`write_brief`):** Python computes exact sample counts, median pay, interquartile range (25th–75th percentile), and confidence tags before the LLM writes narrative prose.
6. **User Output:** Displays the execution trace, four headline KPIs (Open Postings, Median Annual Pay, Pay Disclosure %, Hiring Outlook), executive summary, confidence-tagged insights, job description recommendations, and one-click **JSON / Markdown** downloads.

---

## Flow B: Ambiguous Hiring Request (Human-in-the-Loop Pause & Resume)

**Trigger:** `"Engineer, Texas"`

1. **Ambiguity Detection (`intake`):** Identifies that *"Engineer"* spans multiple disciplines (software, civil, mechanical, electrical) and *"Texas"* covers multiple distinct metro markets (Austin, Dallas, Houston). Sets `is_clear = False` and generates 1–3 targeted questions.
2. **Graph Pause (`clarify` $\rightarrow$ `interrupt()`):**
   * Calls `interrupt()` with a JSON-serializable payload containing the clarifying questions.
   * `InMemorySaver` checkpoints the exact state under the active `thread_id`, halting execution cleanly.
   * In the Streamlit UI (or CLI), the user sees a **Clarification Required** prompt with the questions.
3. **Human Response & Resume (`Command(resume=...)`):**
   * The user replies: `"Software engineer, mid-level, Austin"`.
   * The client invokes `graph.invoke(Command(resume="Software engineer, mid-level, Austin"), config)` using the **same `thread_id`**.
   * LangGraph re-enters `clarify` from its first line (idempotently, with zero side effects before `interrupt()`), receives the user's answer as the return value of `interrupt()`, updates state (`role = "Mid-Level Software Engineer"`, `location = "Austin, Texas"`, `country_code = "us"`, `currency = "USD"`), and proceeds to `draft_plan`.
4. **Audit Trail:** Both the original questions and the user's response are recorded verbatim in the final brief's `run_notes`.

*(Note: If `--approve-plan` / the plan review toggle is active, an optional second `interrupt()` pauses at `review_plan` so the user can inspect or edit the search parameters before API calls execute.)*

---

## Flow C: Low-Volume Market & Bounded Retry Loop

**Trigger:** Niche role or small city yielding `< 5` relevant postings on the initial search.

1. **Initial Search (`retry_count = 0`):** Queries the exact requested role and city over a `30`-day window. Finds fewer than 5 relevant postings.
2. **Retry 1 (`retry_count = 1`):** `route_after_fetch` routes back to `plan_and_fetch`. The agent broadens title variants (e.g., adding adjacent seniority/role terms) and expands the lookback window to **`60` days**.
3. **Retry 2 (`retry_count = 2`):** If still `< 5` relevant postings, `route_after_fetch` triggers a final retry—expanding the window to **`90` days** and widening geography from city to **country-wide**.
4. **Termination & Guardrails:**
   * After 2 retries (`3` total search rounds), `route_after_fetch` stops retrying and proceeds to `analyze_batch` (or directly to `write_brief` if `0` postings remain, rendering a clearly labeled empty-data placeholder).
   * Every broadening step is logged in `run_notes`, and any insight derived after dropping local geography is automatically capped at **`Medium`** confidence.
   * **Fail-Fast on Auth Errors:** HTTP `401`/`403` authentication or quota errors skip retries immediately since widening search criteria cannot resolve invalid credentials.

---

## Flow D: High-Volume Market (`> 200` Postings Parallel Batching)

**Trigger:** Broad, high-demand market (e.g., `"Software Engineer, UK"` with `TARGET_POSTINGS=250`).

1. **Paginated Fetch (`plan_and_fetch`):** Fetches pages of `50` postings from Adzuna until either `TARGET_POSTINGS` (`250`) or `MAX_API_CALLS_PER_RUN` (`12`) is reached, deduplicating across pages.
2. **Parallel Map Fan-Out (`dispatch_after_fetch`):** Splits the deduplicated posting pool into chunks of `50` (e.g., 5 chunks for 250 postings) and returns a list of LangGraph **`Send("analyze_batch", ...)`** objects to process all chunks concurrently within LLM context limits.
3. **Deterministic Reduce (`write_brief`):** Merges `batch_results` via `operator.add`, aggregates global skill frequencies (counted once per posting), computes exact percentiles across all disclosed annual salaries, and synthesizes a single unified Market Brief.

---