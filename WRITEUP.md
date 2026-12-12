# Talent Market Scout Agent — Architecture & Engineering Write-Up

**Core Design Principle:** *The LLM interprets unstructured language; deterministic Python owns arithmetic, guardrails, and graph routing.*

---

## 1. Graph Architecture & State Design

The agent is implemented as an explicit seven-node **LangGraph `StateGraph`** (`intake` $\rightarrow$ `clarify` $\rightarrow$ `draft_plan` $\rightarrow$ `review_plan` $\rightarrow$ `plan_and_fetch` $\rightarrow$ `analyze_batch` $\rightarrow$ `write_brief`), separating semantic reasoning from deterministic execution:

* **Typed State Segmentation (`AgentState`):** State fields are cleanly partitioned by lifecycle stage—raw inputs (`raw_request`, `user_id`), normalized intake (`role`, `location`, `country_code`, `currency`), search metadata (`search_plan`, `retry_count`), and synthesis outputs (`final_brief_json`, `final_brief_md`).
* **Reducers vs. Overwrites:** Append-only collections (`batch_results`, `run_logs`, `errors`) use `operator.add` reducers to safely merge parallel branch outputs without race conditions. Conversely, `postings` uses a standard overwrite reducer because each search round re-deduplicates the full candidate pool globally.
* **Conditional Edges & Map-Reduce Fan-Out:**
  1. **Ambiguity Gate (`should_clarify`):** Routes underspecified requests to `clarify` and well-formed requests directly to `draft_plan`.
  2. **Fetch & Parallel Dispatch (`route_after_fetch`):** Re-routes to `plan_and_fetch` if fewer than 5 relevant postings are retrieved (capped at `retry_count < 2`, yielding up to 3 total searches). Once satisfied or retries are exhausted, it fans out chunks of 50 postings concurrently via LangGraph's **`Send` API** to `analyze_batch`.
* **Plan Isolation:** Separating `draft_plan` and `review_plan` from `plan_and_fetch` ensures that resuming from a pause never re-runs the planning LLM call or mutates approved query parameters.

---

## 2. Human-in-the-Loop (HITL) Mechanics

* **Pause & Thread Persistence:** When `intake` flags an underspecified query (e.g., *"Engineer, Texas"*), `clarify` invokes LangGraph's `interrupt()` with 1–3 targeted questions. State is persisted via `InMemorySaver` keyed by `thread_id`, and resuming with `Command(resume=...)` continues execution cleanly on the same thread.
* **Idempotent Node Design:** Because LangGraph re-executes an interrupted node from its first line upon resume, `clarify` performs zero external API calls or state mutations prior to `interrupt()`.
* **Bounded Clarification & Secondary Gate:** Clarification is intentionally capped at **one round**—if a user's reply remains vague, the agent proceeds with explicit default assumptions logged in `run_notes` rather than trapping the user in a loop. An optional second pause (`review_plan`) lets users inspect or edit the search plan before API calls are spent.

---

## 3. Honest Failure Modes & Edge Cases

* **Skill Undercounting:** Adzuna's search endpoint returns truncated description snippets rather than full job descriptions, making extracted skill counts conservative lower bounds.
* **Single-Sided Outlook Signal:** Job postings capture employer demand but contain no candidate-supply data (e.g., applicant-per-click ratios). Consequently, the `Hiring Outlook` is a directional synthesis rather than a true supply-demand equilibrium metric.
* **Lexical Relevance Drift:** Title-token filtering prevents irrelevant noise (e.g., excluding *"HR Analyst"* from *"Data Analyst"*), but can occasionally drop valid adjacent titles such as *"BI Specialist"*.
* **Geographic Broadening Dilution:** For niche roles or small towns, broadening from city to country level recovers volume but dilutes local specificity; the rubric caps all insights at `Medium` confidence and flags the drop in `run_notes`.
* **Compensation Heuristics:** Currency-specific hourly/monthly annualization cutoffs (e.g., INR vs. USD) and static FX conversion rates can misclassify atypical stipends or part-time contracts.
* **Non-Deterministic Ambiguity & Empty States:** Boundary queries can vary slightly across LLM calls (mitigated by a deterministic fallback list of generic titles). When zero usable postings survive retries, the Pydantic schema still requires an outlook enum, so the agent emits a clearly labeled placeholder.
* **Narrow Number Verification:** The post-generation guard strips sentences containing numbers absent from Python's computed facts dictionary, preventing invented figures, though it cannot catch subtle qualitative overstatements.

---

## 4. What I Would Build Next

1. **Offline Evaluation Suite:** Curate a golden dataset of 50+ hiring prompts (clear, ambiguous, niche, and multi-currency) to benchmark clarification precision and skill-canonicalization F1 across model updates.
2. **Two-Sided Market Signals:** Integrate talent-supply proxies (e.g., regional candidate density or application-rate benchmarks) so the hiring outlook reflects both demand and supply.
3. **Multi-Source Ingestion & Fuzzy Deduplication:** Pair Adzuna with a second licensed jobs source providing full job descriptions, upgrading exact tuple deduplication to embedding or MinHash similarity matching.
4. **Production Persistence & Multi-Tenancy:** Replace `InMemorySaver` and `InMemoryStore` with **PostgreSQL-backed checkpointers/stores**, add user authentication, and pull live daily FX rates.