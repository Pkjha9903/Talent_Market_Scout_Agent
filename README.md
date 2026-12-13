# Talent Market Scout Agent

A Streamlit application that turns a hiring request into an evidence-based talent-market brief. LangGraph manages request clarification, bounded Adzuna searches, analysis, and report generation. Numeric market statistics are calculated in Python; the LLM is used for structured skill extraction and an optional short narrative.

## Architecture

```text
Streamlit chat-style UI with structured request and answer forms
    -> LangGraph StateGraph (MemorySaver, thread_id)
       -> intake_request -> validate_request
          -> clarify_request [interrupt / resume] -> plan_search
       -> fetch_jobs -> check_postings -> (broaden_search -> fetch_jobs, up to 2 times)
       -> analyze_market -> generate_report -> JSON + Markdown
```

The application entry point is `app.py`. `graph/workflow.py` builds the graph, `graph/state.py` defines its typed state, `tools/jobs_api.py` contains the bounded Adzuna client and LangChain tool, `services/job_processor.py` normalizes/deduplicates/filters results, `services/market_analyzer.py` computes statistics and extracts skills in bounded batches, and `services/report_generation.py` validates and renders the report.

### State and checkpointing

`TalentScoutState` holds the original `HiringRequest`, working role/location fields, clarification questions and answers, `SearchPlan`, normalized `JobPosting` records, retry counters, analysis, validated `MarketBrief`, rendered outputs, and run notes/errors. LangGraph's `MemorySaver` keeps checkpoint state for a Streamlit server process. Clarification resumes with `Command(resume=...)` and the same `thread_id`; the UI retains that ID in session state.

MemorySaver is process-local memory. A process restart clears pending sessions; durable resume across restarts is not configured.

### Human-in-the-loop

`validate_request` routes sufficiently specific requests directly to `plan_search`. Vague roles or broad regions route to `clarify_request`, which generates up to three targeted questions and calls LangGraph `interrupt()`. Streamlit renders the questions and resumes the checkpoint with the user's answers. Clarification does not restart the graph.

### Tool calling and external data

`search_adzuna_jobs` is a LangChain `@tool` with a Pydantic argument schema. The low-cost Gemini model can emit a structured tool call; validated `title`, `location`, `country`, date, salary, and page arguments are passed to the Adzuna client. When a search is insufficient, the low-cost model proposes alternative titles and a broader date window; the graph then asks it to call the jobs tool again with that updated plan. If it does not issue a valid tool call, the graph invokes the same tool with its validated plan as a bounded fallback. Adzuna credentials and Gemini credentials are read from environment variables. The API client uses the documented `GET /v1/api/jobs/{country}/search/{page}` endpoint, caps pages/results/concurrency, retries transient failures with exponential backoff, and logs request status without logging credentials.

The graph's maximum two search-broadening retries are separate from HTTP retry attempts and pagination. Search results are normalized, deduplicated, and relevance-filtered after each attempt. If the LLM proposal fails, a deterministic title-variation fallback is used and recorded in run notes. API errors are recorded and do not generate synthetic job records.

### Analysis and report

Demand, posting-date, employer, salary, and skill-frequency calculations are based on the deduplicated posting records. Salary ranges are annualized only when the source period is known; currencies remain separate, and missing or unusable salary values are excluded. LLM skill extraction is split into configurable count/token-bounded batches, validated per batch, and failed batches fall back to the deterministic dictionary with an incomplete-analysis note. The Pydantic `MarketBrief` contains the summary, evidence-linked insights, recommendations, one hiring-outlook classification, and run notes. The report does not infer candidate supply from vacancy counts.

The hiring-outlook rule is deterministic and documented in `services/report_generation.py`: **Hard to fill** requires at least 20 relevant and dated postings, at least half of dated postings recent, at least five named employers, and no employer representing over half of all postings. **Favourable** requires at least eight relevant and dated postings, at most one quarter recent, no more than two named employers, and one employer representing at least half of postings. Other or insufficient evidence maps to **Competitive**. These signals describe observed employer demand; they do not measure candidate supply or time-to-fill.

## Technology

- Python 3.11+
- LangGraph and LangChain Google GenAI
- Gemini API
- Adzuna Jobs API
- Pydantic v2
- Streamlit
- httpx, python-dotenv

Dependencies are in `requirements.txt`.

## Setup

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in `.env`. The checked-in `.env.example` contains blank credential values only. Never commit `.env`.

Optional model and bounded-work settings can be adjusted in `.env`:

| Variable | Default | Purpose |
|---|---:|---|
| `CLARIFICATION_MODEL` | `gemini-3.5-flash-lite` | Low-level model for tool selection/clarification |
| `REPORT_MODEL` | `gemini-3.8-flash` | Medium-level model for skill extraction/report narrative |
| `ADZUNA_TIMEOUT_SECONDS` | 20 | Per-request timeout |
| `ADZUNA_MAX_RETRIES` | 3 | HTTP transient/rate-limit retries (independent of graph retries) |
| `ADZUNA_MAX_PAGES` | 5 | Page ceiling per API search |
| `ADZUNA_MAX_POSTINGS` | 250 | Overall result ceiling |
| `SEARCH_TARGET_POSTINGS` | 25 | Collection target |
| `SEARCH_MIN_POSTINGS` | 15 | Threshold that triggers broadening |
| `SEARCH_BROADEN_MAX` | 2 | Maximum graph-level broadened searches |
| `LLM_BATCH_SIZE` | 25 | Maximum postings per extraction batch |
| `LLM_TOKEN_BUDGET` | 8000 | Estimated prompt token ceiling per batch |
| `LLM_MAX_CONCURRENCY` | 2 | Maximum concurrent LLM batches |
| `LLM_MAX_RETRIES` | 2 | Per-batch LLM retry budget |

## Run

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. Enter the hiring request in the assistant's structured form. Requests, clarifying questions, answers, and completion messages appear as a chat transcript. If clarification appears, answer the displayed questions; the app resumes the same thread. Completed runs show market sections and provide JSON/Markdown downloads. Start a new conversation to run another request.

### Backend logs

Expand **Backend execution logs** on a paused or completed run to inspect graph stages, the search request, Gemini's tool-call arguments/message, and a compact sample of the normalized Adzuna response. Job descriptions and API credentials are omitted. The terminal running Streamlit also shows Python logger warnings and errors.

The graph runs in the Streamlit process; there is no separate backend server to launch. To check backend configuration without starting the UI, run `python main.py`. To exercise backend behavior with offline fixtures, run `python -m unittest discover -s tests -v`.

## Automated tests

```powershell
python -m unittest discover -s tests -v
```

The suite uses synthetic fixtures and mocked HTTP/model calls; it does not require live credentials or make network requests. The tests cover clear and ambiguous routing, same-thread interrupt/resume, bounded broadening, API validation/retries, normalization/deduplication/relevance, batch handling, salary and skill calculations, schema validation, and API-failure reporting.

## Sample runs

See `samples/`. Each run has a JSON artifact and readable Markdown. Sample generation uses bounded Adzuna requests when API credentials are available; the artifact metadata identifies whether postings came from Adzuna or a synthetic fixture. Automated test fixtures are synthetic and are not presented as collected market data. Samples record clarification questions and the final validated report. Refresh samples with:

```powershell
python samples/generate_samples.py
```

## Known limitations

- Adzuna coverage and salary disclosure vary by country, query, and employer; results are a snapshot, not a complete census.
- Adzuna often omits salary periods. Such values are not annualized and are excluded from annual salary percentiles.
- No currency conversion is performed.
- Vacancy counts cannot establish candidate supply, time-to-fill, or hiring difficulty; the hiring outlook is directional.
- Skill extraction can be incomplete if an LLM batch fails; deterministic fallback and run notes make this visible.
- MemorySaver is not a persistent production checkpoint store.
- Location and role relevance screening is deterministic and may miss legitimate variants or exclude unusual titles.
- The current test suite verifies behavior with controlled fixtures; a test pass does not guarantee live API/model availability.

## Review notes

Run `python -m unittest discover -s tests -v` before a demo. Keep `.env` local, verify Adzuna/Gemini credentials are valid, and use a small target/page ceiling during a live demonstration. See `samples/` for completed example artifacts and the source label in their metadata.
