# SHL Conversational Assessment Recommender

A stateless FastAPI service that turns a vague hiring need into a grounded shortlist of
**SHL Individual Test Solutions** through multi-turn dialogue: it clarifies vague requests,
recommends 1–10 assessments with real catalog URLs, refines the shortlist as constraints
change, compares named assessments using only catalog evidence, and refuses anything
out of scope (general hiring/legal advice, prompt injection).

## Architecture

```
app/
  main.py       FastAPI app: GET /health, POST /chat
  schema.py     Pydantic request/response models (matches the spec exactly)
  catalog.py    Loads data/catalog.json, BM25 lexical retrieval + filters
  agent.py      Conversation state machine: guardrail -> extract -> route -> respond
  llm.py        Provider-agnostic LLM client (Anthropic / Groq / OpenAI / Gemini)
  prompts.py    System prompts for each LLM call
data/
  catalog.json  73-item snapshot of SHL Individual Test Solutions (see NOTES below)
eval/
  evaluate.py   Recall@10 + groundedness + behavior-probe harness
  traces/       Synthetic persona/fact/expected-shortlist traces
tests/
  test_api.py   pytest suite (schema, clarify, recommend, refine, compare, refuse)
```

### Why this design
- **Retrieval**: BM25 (rank_bm25) over a corpus string per assessment (name +
  description + job levels + keywords), plus hard filters for test type, max
  duration, remote/adaptive requirements extracted from the conversation. BM25
  was chosen over embeddings so the service has **zero cold-start model download**
  and works even with no LLM key at all — important for a free-tier host with a
  30s per-call timeout and a 2-minute cold-start allowance.
- **LLM usage is layered, not load-bearing**: an LLM (if configured) does three
  things — (1) classify scope/injection, (2) extract structured requirements
  from the whole conversation (role, skills, seniority, test types, duration,
  remote/adaptive, comparison targets, "ready to recommend"), (3) write the
  natural-language reply. If no LLM key is set, or a call fails/times out,
  every step has a **deterministic rule-based fallback** (regex/keyword-based),
  so the service degrades gracefully instead of crashing or timing out.
- **Groundedness guarantee**: recommendations are *never* produced by the LLM —
  they always come from `Catalog.search()` / `Catalog.find_by_name()` against
  `data/catalog.json`. The LLM only writes prose *around* a candidate list it is
  given; a post-generation check (`_validate_grounded`) scans the reply for any
  catalog assessment name that wasn't in the candidate set and swaps in a safe
  templated sentence if one slips in.
- **Statelessness**: every `/chat` call re-derives the full requirement state
  from the entire `messages` history, so refinement ("actually, add personality
  tests") naturally updates the shortlist instead of resetting it, with no
  server-side session store.

## Running locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hiring a Java developer who works with stakeholders"}]}'
```

Works with **no environment variables set** (rule-based fallback mode). To enable LLM-backed
reasoning, set exactly one of:

```bash
export ANTHROPIC_API_KEY=sk-ant-...     # uses claude-3-5-haiku by default
# or
export GROQ_API_KEY=gsk_...             # uses llama-3.1-8b-instant by default (free tier)
# or
export OPENAI_API_KEY=sk-...
# or
export GOOGLE_API_KEY=...               # Gemini
```
Override the model with `LLM_MODEL=...`. Override provider selection with `LLM_PROVIDER=anthropic|groq|openai|gemini`.

## Running tests & evaluation

```bash
pytest tests/ -v
python eval/evaluate.py                                  # in-process
python eval/evaluate.py --base-url https://your-deployed-url  # against a live deployment
```

## Deploying (free tiers)

**Render / Railway / Fly / Hugging Face Spaces (Docker)**
1. Push this folder to a GitHub repo.
2. Create a new Web Service from the repo; it will pick up the `Dockerfile` (or `Procfile`).
3. Set the `GROQ_API_KEY` (or another provider key) as an environment variable — Groq's
   free tier is fast enough to stay well within the 30s per-call timeout.
4. Note: free-tier instances sleep after inactivity; the grader is told to allow up to 2
   minutes for the first `/health` call, which is already accounted for in this service
   (no heavy model to load at startup — cold start is just Python + BM25 index build,
   which takes well under a second).

## Data notes

`data/catalog.json` is a curated snapshot of real SHL **Individual Test Solutions**
(Knowledge & Skills, Personality & Behavior, Ability & Aptitude, Biodata & SJT,
Simulations, Competencies, Development & 360, Assessment Exercises), built from
verified product names/URLs on shl.com and public documentation of the catalog
structure. The sandboxed dev environment used to build this could not execute the
JS-paginated `shl.com` catalog browser, so this snapshot (73 items) stands in for a
full live scrape. **`data/scrape_catalog.py` is provided** as the real scraper to run
in an environment with full internet access to regenerate `catalog.json` against the
live, complete catalog (it targets the catalog's paginated table and each assessment's
detail page). Swapping in a larger `catalog.json` requires no code changes — the
retrieval layer is fully data-driven.

## Known limitations / what didn't work

- Sentence-embedding retrieval (tried `sentence-transformers`) was dropped in favor of
  BM25: the model download added ~400MB and 10-20s to cold start on free hosting tiers,
  which risked the 2-minute wake-up budget and made local iteration slower for a small
  (73-item) catalog where lexical overlap is already a strong signal.
- Pure LLM-only slot filling (no regex fallback) was tried first; it worked well but made
  the service fully dependent on an external API for *every* turn, which is risky given
  the 30s per-call timeout and free-tier rate limits. The current hybrid only calls the
  LLM when configured and falls back instantly on any failure/timeout.
- A stricter "one edit = full reset" version was rejected because it failed the refine
  requirement in the spec; recomputing constraints from the *entire* history each turn
  fixed this without needing conversation-level state.
