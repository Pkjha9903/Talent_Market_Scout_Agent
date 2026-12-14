# Talent Market Scout — Technical Write-Up

## 1. Architecture

The agent is implemented as a LangGraph `StateGraph` using the typed `TalentScoutState` schema and a `MemorySaver` checkpointer. The Streamlit application runs the graph in-process and assigns a `thread_id` to each search so an interrupted run can resume from its saved graph state.

The workflow separates orchestration, external data retrieval, and analysis:

1. **LangGraph orchestration:** Nodes handle intake, validation, clarification, search planning, plan approval, job retrieval, posting checks, search broadening, market analysis, and report generation. Conditional edges choose whether clarification is needed and whether results should trigger another bounded search attempt.
2. **Adzuna tool integration:** Job search is exposed through the LangChain `@tool` `search_adzuna_jobs`. The Python tool validates arguments, makes bounded API requests, normalizes results, and handles API failures. Retrieved postings are normalized, deduplicated, and checked for role and location relevance before analysis.
3. **Market calculations and output:** Python computes demand, employer, date, salary, and final skill-frequency statistics from collected postings. Gemini is used for selected tasks such as tool calling, search broadening, skill extraction, and an optional summary. The final `MarketBrief` is validated with Pydantic and rendered as JSON and Markdown.

Skill extraction is split into posting- and token-bounded batches. Concurrency is configurable and defaults to one concurrent batch to reduce Gemini rate-limit pressure. Failed batches are retried independently and then use deterministic skill extraction as a fallback.

## 2. Human-in-the-Loop

The workflow has two user pauses, both implemented with LangGraph `interrupt()` and resumed with the same `thread_id`.

### Request clarification

`validate_request` uses lightweight role and location checks to decide whether more detail is needed. If the request is ambiguous, `clarify_request` presents up to three targeted questions and pauses the graph. Streamlit collects answers and resumes with `Command(resume={"answers": ...})`. The node applies the supplied answers to the working role, location, and experience fields and records clarification details in graph state.

### Search-plan approval

Once the search plan has been generated, `approve_search_plan` pauses before the first Adzuna fetch. The user can approve it or edit the role, location, Adzuna country, experience, work mode, currency, title variations, recency window, and target posting count. Edited values are validated, saved into graph state, and recorded as an assumption before the same thread resumes and continues to `fetch_jobs`.

This lets the user clarify an incomplete request early and still review or change the proposed search immediately before external retrieval begins.

## 3. Failure Modes

- **Sparse salary disclosure:** Adzuna may return postings without usable salary details. Those postings are excluded from salary statistics; unavailable salaries are not guessed, and currencies are not combined or converted.
- **Incomplete market coverage:** Adzuna results are a query-dependent snapshot. Heuristic role and location filtering may omit unusual but valid matches, and broadening is limited to two graph retries.
- **Gemini errors or quota limits:** Skill batches retry within configured limits. If extraction continues to fail, deterministic dictionary-based extraction is used and the report notes that skill analysis may be incomplete. Narrative generation also has a deterministic fallback.
- **Checkpoint lifetime:** `MemorySaver` stores checkpoints in process memory. A Streamlit server restart clears paused runs; persistent checkpoint storage is not configured.
- **Hiring-outlook limitations:** The classification is a transparent heuristic based on employer-side posting signals. It cannot determine candidate availability or actual time-to-fill.

## 4. What's Next

1. **Persistent checkpoints:** Configure a SQLite or Postgres LangGraph checkpointer so paused searches survive process restarts and can be hosted reliably.
2. **LangGraph `Send` batching:** Replace or complement the bounded thread-pool batch execution with graph-native fan-out for parallel skill analysis when large posting sets justify it.
3. **Broader country and location handling:** Improve country inference and relevance checks for markets outside the currently recognized location hints.
4. **Currency conversion:** If salary comparisons across currencies are needed, add a trusted exchange-rate source and include the conversion date and original salary evidence in the report.
5. **Evaluation and live monitoring:** Expand the fixed test scenarios and measure relevance precision, latency, API failure handling, and model fallback behavior; monitor live API and Gemini quota errors separately.

The pre-fetch search-plan approval pause is already implemented, so it is part of the current workflow rather than a future feature.
