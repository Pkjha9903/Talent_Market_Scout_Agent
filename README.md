# Talent Market Scout Agent

Talent Market Scout turns a hiring request into an evidence-backed market brief. It uses a typed LangGraph workflow to clarify ambiguous requests, plan and fetch real job postings from Adzuna, analyze the collected evidence, and produce validated JSON and Markdown reports in a Streamlit interface.

The project is built for the Joveo Talent Market Scout assessment. It demonstrates explicit graph routing, a resumable human-in-the-loop pause, bounded tool/API use, deterministic market calculations, structured LLM output, and honest reporting of incomplete evidence.

## What it produces

- Relevant unique posting counts, posting-date activity, and top employers.
- Salary disclosure rates and annualized percentiles, grouped by currency. Salary values with unknown periods or currencies are excluded from comparable statistics; currencies are never mixed.
- Skills ranked by the number and share of relevant postings that mention them.
- A validated brief with a summary, evidence-linked confidence-tagged insights, recommendations, one hiring-outlook classification, and run notes.
- Downloadable JSON and readable Markdown.

The hiring outlook is a directional interpretation of employer-side vacancy data. Job-posting counts cannot establish candidate availability, time-to-fill, or hiring difficulty by themselves.

## Architecture

```text
START
  |
intake_request
  |
validate_request
  |-- clear -------------------------------> plan_search
  `-- ambiguous role or location --> clarify_request
                                      | (interrupt; resume same thread_id)
                                      `----------------> plan_search
                                                           |
                                                   approve_search_plan
                                      (interrupt; user can approve or edit)
                                                           |
                                                       fetch_jobs
                                                           |
                                                      check_postings
                     +-------------------------------------+----------------------+
                     |                                     |                      |
       enough relevant unique                 too few; retries remain    retry limit reached
                     |                         and fetch succeeded       or fetch failed
                     |                                     |                      |
                     |                              broaden_search               |
                     |                                     |                      |
                     |                                     `----> fetch_jobs      |
                     +--------------------------+-------------------------------+
                                                |
                                          analyze_market
                                                |
                                          generate_report
                                                |
                                      END (JSON + Markdown)
```

`app.py` is the Streamlit frontend and invokes the graph in the same Python process; there is no separate backend server. `graph/workflow.py` constructs the `StateGraph`. Nodes return partial state updates, and conditional edges make the clarification and insufficient-postings decisions explicit. `graph/state.py` defines the typed state, while Pydantic models in `models.py` validate requests, postings, analysis, and the final brief.

### Workflow steps

1. **Intake and validation:** `intake_request` copies the submitted fields into typed graph state. `validate_request` checks whether the role and location are specific enough. The current check is a lightweight heuristic, not an LLM classification.
2. **Clarification:** An unclear request enters `clarify_request`. It prepares up to three targeted questions and calls LangGraph `interrupt()`. The UI displays the questions and resumes with `Command(resume=...)`, using the original `thread_id`; the answers and resulting assumptions are stored in state. Clear requests skip this pause.
3. **Plan approval:** `plan_search` creates a typed plan containing the role query, location, country, recency window, and target count. `approve_search_plan` then pauses with `interrupt()` before the first API call. The user can approve the plan as-is or edit the role, location, experience, work mode, currency, title variants, recency window, and target count. Edits are validated and recorded in run assumptions. The same checkpoint thread resumes and only then proceeds to retrieval.
4. **Retrieval:** The bound Gemini model can call the LangChain `@tool` `search_adzuna_jobs`; validated tool arguments are passed to the Adzuna client. The response is normalized, deduplicated, and deterministically filtered for role and location relevance before being stored.
5. **Posting check and broadening:** `check_postings` counts relevant unique results against the configured minimum. If the count is low and no fetch error occurred, `broaden_search` asks the low-level Gemini model for title variants and a wider date range. The graph tries at most two broadened searches. If the model proposal fails, deterministic title variants are used. Once the retry limit is reached, or fetching fails, analysis continues with the available postings and the report records the limitation. API pagination and HTTP retries have separate limits from graph-level search broadening.
6. **Analysis:** Python calculates demand, dates, employers, salary statistics, and skill frequencies. Gemini extracts skills from bounded batches; each response is validated with Pydantic. Failed batches are retried independently and use a deterministic dictionary fallback, with incomplete analysis recorded in the run notes.
7. **Report generation:** `generate_report` builds a validated `MarketBrief`, serializes JSON, and renders Markdown. Numeric insights retain the posting IDs that support them.

### Graph state and checkpointing

`TalentScoutState` is a `TypedDict` organized around the stages of a run:

| State fields | Purpose |
|---|---|
| Request, role, location, experience, work mode, currency | Original input and working values updated after clarification |
| Clarification questions, answers, assumptions | Human-in-the-loop conversation and trace of user-provided details |
| `search_plan`, `search_history`, `job_postings` | Current Adzuna plan, repeated-query guard, and normalized relevant postings |
| `retry_counter`, search limits, `enough_postings`, `broaden_pending` | Independent API/LLM counters and bounded graph routing decisions |
| `analysis`, `report`, `report_json`, `report_markdown` | Validated analysis and final output artifacts |
| `backend_logs`, `errors`, `run_notes` | Observable stages, recoverable failures, assumptions, and limits |

The graph uses LangGraph `MemorySaver`. Streamlit assigns a unique `thread_id` per run and reuses it on both the clarification and plan-approval resumes, so the workflow continues from its checkpoint instead of restarting. `MemorySaver` is process-local: restarting the Streamlit process clears its checkpoints, so resuming across restarts is not supported.

## Market analysis and reporting rules

### Demand and volume

- Relevant posting counts are measured after normalization, deduplication, and role/location relevance filtering.
- Posting dates are grouped by calendar month; recent activity uses a configurable rolling date window and only parseable dates.
- Employer counts use named employers and unique postings.

### Compensation

- Salary amounts are normalized to annual values only when a supported period is known: annual, monthly, weekly, daily, or hourly.
- The posting's salary range is represented by its midpoint before annualization. Hourly, daily, and weekly annualization use 2,080 hours, 260 days, and 52 weeks per year; monthly values use 12 months.
- Currency groups remain separate because the project does not perform exchange-rate conversion.
- Missing salaries are excluded rather than treated as zero. Unknown salary periods/currencies are disclosed as unusable and are excluded from annualized percentiles.

### Skills and batching

- Gemini extracts technical and relevant professional skills from job titles and descriptions. Python normalizes common aliases (for example, Postgres/PostgreSQL) and counts each skill at most once per posting.
- Batch size, estimated token budget, description length, concurrency, and retry count are configurable. The default batch size is 25 postings. Batches are constrained by both posting count and estimated prompt tokens; successful batches are not rerun when another batch fails.
- Final frequencies are calculated from posting-level results across the full deduplicated dataset, not by averaging batch percentages.

### Confidence and hiring outlook

Every insight includes a support count, a confidence tag, a short justification, and supporting posting IDs. Confidence thresholds are defined in `services/report_generation.py`: **Low** for fewer than 8 supporting postings, **Medium** for 8–19, and **High** for 20 or more. These tags describe evidence volume, not statistical certainty.

The report assigns exactly one hiring outlook. The deterministic rule uses posting volume, recent activity, named-employer count, and employer concentration:

- **Hard to fill** requires at least 20 relevant and dated postings, at least half of dated postings in the recent window, at least five named employers, and no employer with more than half of all relevant postings.
- **Favourable** requires at least 8 relevant and dated postings, at most one quarter of dated postings in the recent window, no more than two named employers, and one employer with at least half of all relevant postings.
- All other or insufficient evidence is classified as **Competitive**.

These are transparent employer-demand heuristics. Vacancy data alone cannot measure talent supply, candidate availability, actual hiring difficulty, or time-to-fill; the report states this limitation.

## Project structure

```text
.
├── app.py                         # Chat-style Streamlit UI, live workflow stages, interrupt/resume
├── config.py                      # Typed environment settings and bounds
├── llm_pick.py                    # Gemini model selection
├── main.py                        # Non-secret backend configuration check
├── models.py                      # Pydantic request, posting, analysis, and report schemas
├── graph/
│   ├── state.py                   # Typed graph state and initial state
│   └── workflow.py                # Nodes, routing, checkpointed graph construction
├── tools/
│   └── jobs_api.py                # Adzuna client, bounded retries, LangChain tool calling
├── services/
│   ├── job_processor.py           # Normalization, deduplication, relevance filtering
│   ├── market_analyzer.py         # Deterministic stats and batched skill analysis
│   └── report_generation.py       # Confidence, outlook, validated brief, JSON/Markdown
├── samples/                       # Two completed sample runs (JSON and Markdown)
├── tests/                         # Offline unit and workflow tests
├── .env.example                   # Blank credential template and optional settings
└── requirements.txt
```

## Requirements

- Python 3.11 or later.
- A Gemini API key.
- Adzuna API app ID and app key.
- Internet access at runtime for Gemini and Adzuna calls.

## Installation and configuration

From the project root, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`. Keep `.env` local; it is listed in `.gitignore`. `.env.example` contains blank credential values only. Never commit real keys or the assessment PDF.

### Environment settings

All settings have defaults and bounded values in `config.py`; change them in `.env` as needed.

| Variable | Default | Description |
|---|---:|---|
| `CLARIFICATION_MODEL` | `gemini-3.5-flash-lite` | Low-level Gemini model used for search tool selection and search broadening. Clarification questions themselves are generated by deterministic rules. |
| `REPORT_MODEL` | `gemini-3.8-flash` | Medium-level Gemini model used for skill extraction and optional narrative summary. |
| `ADZUNA_TIMEOUT_SECONDS` | `20` | Timeout per API request. |
| `ADZUNA_MAX_RETRIES` | `3` | HTTP retry budget for rate limits and transient failures; separate from graph retries. |
| `ADZUNA_BACKOFF_BASE_SECONDS` | `1` | Base exponential retry delay. |
| `ADZUNA_MAX_CONCURRENCY` | `1` | Maximum concurrent page requests. |
| `ADZUNA_MAX_PAGES` | `5` | Maximum pages fetched per search. |
| `ADZUNA_RESULTS_PER_PAGE` | `50` | Results requested per Adzuna page. |
| `ADZUNA_MAX_POSTINGS` | `250` | Maximum collected postings. |
| `SEARCH_TARGET_POSTINGS` | `25` | Desired relevant posting count. |
| `SEARCH_MIN_POSTINGS` | `15` | Relevant posting threshold before broadening. |
| `SEARCH_BROADEN_MAX` | `2` | Maximum broadened search attempts. |
| `LLM_BATCH_SIZE` | `25` | Maximum postings in one skill-extraction batch. |
| `LLM_TOKEN_BUDGET` | `8000` | Estimated prompt token ceiling per batch. |
| `LLM_DESCRIPTION_CHARS` | `400` | Maximum description characters sent per posting for skill extraction. |
| `LLM_MAX_CONCURRENCY` | `1` | Maximum concurrent skill batches; defaults to serial calls to reduce Gemini rate limits. |
| `LLM_MAX_RETRIES` | `1` | One retry after the first failed skill batch call. |
| `LLM_RETRY_BACKOFF_SECONDS` | `1` | Base delay for exponential backoff between skill batch attempts. |

## Run the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. Enter a role and location in the chat composer (for example, `Data Analyst, Bangalore`); optional experience, work mode, and currency are in the sidebar. While the graph runs, the expanded status panel streams completed workflow stages and skill-batch progress so the interface shows what the agent is doing. If the request is ambiguous, answer the clarification questions and continue the same run. Once complete, inspect the report sections and download its JSON or Markdown output. The workflow streams progress rather than partial JSON tokens because the final report is schema-validated after analysis completes.

The **Backend execution logs** expander shows graph stages, tool-call arguments, a compact sample of returned postings, posting checks, and analysis/report status. The terminal running Streamlit also displays backend logger output. There is no separate backend command or server. To check configuration without opening the UI:

```powershell
python main.py
```

## Tests

Run the automated suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

Tests use synthetic postings and mocked API/model calls; they do not require live credentials or make network requests. They cover graph routing, clarification interrupt/resume with the same thread, bounded broadening, Adzuna tool validation and failures, normalization/deduplication/relevance, salary statistics, skill counting, batch retries, and Pydantic report validation.

## Sample runs

The `samples/` directory contains two completed runs, each with JSON and Markdown output:

1. **Data Analyst, Bangalore** — clear request; no clarification pause.
2. **Engineer, Texas** — ambiguous request; includes the questions and answers used to resume.

Sample metadata records the source and number of postings collected. The checked-in sample artifacts were generated from Adzuna data and are snapshots, not current live results. Synthetic test fixtures are identified in tests and are not represented as collected postings. To refresh the examples with configured credentials, run:

```powershell
python samples/generate_samples.py
```

## Known limitations

- The clear-request and country-selection checks are lightweight heuristics. The current country mapping treats India city hints as India and otherwise defaults to the United States; add or refine country/location mapping for other markets before relying on them.
- Adzuna coverage, dates, employer names, and salary disclosure vary by query and country; results are a snapshot, not a complete census.
- Adzuna may return salary amounts without a salary period. Those amounts are not annualized when their period is unknown.
- No currency conversion is performed.
- Deterministic role and location relevance screening can exclude unusual but valid title/location variants.
- Skill extraction depends on model output and may be incomplete after retries; deterministic fallback and run notes expose that condition.
- Hiring outlook is an employer-demand heuristic and cannot determine candidate supply or actual time-to-fill.
- `MemorySaver` loses checkpointed conversations when the Streamlit process stops.
- A passing offline test suite does not guarantee live Gemini or Adzuna availability.

## Assessment scope

Implemented: typed LangGraph workflow, clarification and pre-fetch plan approval using `interrupt()` and same-thread resume, `MemorySaver` checkpointing, conditional clarification and posting-sufficiency routing, LangChain Adzuna tool calling, bounded search broadening, structured Pydantic reporting, a Streamlit pause/resume UI, tests, and two sample runs.

Not implemented: durable cross-process checkpoint storage, LangGraph `Send` parallel analysis, and long-term preference storage with LangGraph `Store`. These are optional extensions, not required for the current workflow.
