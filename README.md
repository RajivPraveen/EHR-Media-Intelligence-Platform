# EHR Media Intelligence Platform

Clinical staff lose hours hunting through unstructured patient media — lab PDFs, imaging notes, discharge summaries, scanned documents — that live outside the structured fields of an EHR. This project is an end-to-end pipeline that ingests raw, messy EHR exports, cleans and normalizes them to **HL7 FHIR R4**, generates **AI clinical summaries**, and puts it all behind **natural-language semantic search** with a FastAPI backend and a clinician-facing web UI.

It runs **fully offline with zero API keys** — deterministic template summaries and a hashing embedder keep everything reproducible. Drop in an Anthropic/OpenAI key or let it download `all-MiniLM-L6-v2`, and it transparently upgrades to live LLM summaries and transformer embeddings.

## What it looks like

Type a clinical question in plain English and get ranked matches across every patient's documents, lab reports, and AI summaries:

![Search landing page](docs/images/01-landing.png)

Results come back as cards showing the patient, MRN, date, resource-type badge, a relevance score, and a summary snippet:

![Ranked search results](docs/images/02-results.png)

Click any result to open a detail drawer with the full AI summary — chief concern, key diagnoses, recent media, flagged anomalies, a confidence badge, the AI disclaimer, and the linked FHIR resources behind it:

![Patient detail drawer](docs/images/03-patient-drawer.png)

Narrow results with the resource-type dropdown and date-range pickers — here, only `DiagnosticReport` records for a kidney-failure query:

![Filtered search](docs/images/04-filtered-search.png)

## How it works

The pipeline runs in five stages, one per module:

| Task | Module | What it does |
|------|--------|--------------|
| 1 | `app/ingestion.py` | Load JSON/CSV/OCR text, normalize dates/MRNs/gender, merge duplicates, and audit every change |
| 2 | `app/fhir_mapping.py` | Map to FHIR R4 `Patient`, `Encounter`, `DocumentReference`, `Observation`, and `DiagnosticReport` bundles |
| 3 | `app/summarization.py` | Structured AI summaries with caching (Claude/OpenAI, or an offline template fallback) |
| 4 | `app/search.py` | Semantic search via ChromaDB, with a NumPy cosine-similarity fallback |
| 5 | `app/main.py` + `frontend/` | REST API + Tailwind search UI with the patient detail drawer |

## Quick start

Requires **Python 3.11+**.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) copy the env template for live LLM summaries
cp .env.example .env   # add ANTHROPIC_API_KEY to enable Claude

# 4. Run the pipeline on all sample data
python scripts/run_pipeline.py

# 5. Start the API + web UI
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and try queries like *"suspicious lung nodule"*, *"acute ischemic stroke"*, or *"pulmonary embolism"*.

> Tip: you can re-run `python scripts/run_pipeline.py` while the server is running — the search layer recovers gracefully if the Chroma index is rebuilt underneath it.

## Sample data

Everything under `data/` is auto-discovered on startup:

| File | Format | Content |
|------|--------|---------|
| `sample_ehr.json` | JSON | Epic-style export — cardiology, oncology, nephrology, psychiatry, stroke, HIV, sepsis, and more |
| `sample_notes.csv` | CSV | Progress notes, imaging, and pathology across specialties |
| `sample_emergency.csv` | CSV | ED triage notes — asthma, PE, appendicitis, syncope |
| `sample_labs.txt` | Plain text | OCR lab/imaging dumps with block delimiters |

The dataset deliberately includes **24+ clinical scenarios** and realistic data-quality edge cases: duplicate MRNs, conflicting DOB/name, missing demographics, transposed dates, empty documents, and records with no identifiers at all.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness + patient/search-unit counts |
| GET | `/meta` | Pipeline stats (embedder, LLM provider, validation) |
| GET | `/validation` | FHIR bundle validation report |
| POST | `/search` | Natural-language search (JSON body) |
| GET | `/search` | Same search via query parameters |
| GET | `/patients` | List all patients |
| GET | `/patients/{id}` | Demographics, AI summary, linked FHIR resources, audit log |
| GET | `/patients/{id}/bundle` | Raw FHIR R4 collection bundle |
| GET | `/` | Web UI |

### Search examples

```bash
# POST with a JSON body
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "suspicious lung nodule", "top_k": 5}'

# GET with query parameters + a resource-type filter
curl "http://127.0.0.1:8000/search?query=pulmonary+embolism&top_k=3&resource_types=DiagnosticReport"
```

Optional filters: `resource_types` (`DocumentReference`, `DiagnosticReport`, `Summary`), `date_from`, and `date_to`.

## Configuration

Copy `.env.example` to `.env`. The key variables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | — | Enable Claude summarization |
| `OPENAI_API_KEY` | — | Enable OpenAI summarization (if no Anthropic key) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `EHR_PREFER_TRANSFORMER` | `1` | Set to `0` to force the offline hashing embedder |
| `SUMMARY_MAX_WORDS` | `200` | Max narrative length |

Everything persistent is written to `storage/` (SQLite DB, FHIR bundle JSON files, the Chroma index, and the summary cache).

## Testing

```bash
EHR_PREFER_TRANSFORMER=0 pytest -v
```

The suite (52 tests) covers ingestion edge cases, full multi-file ingest, FHIR validation, summarization, semantic-search relevance and performance, and API integration. Setting `EHR_PREFER_TRANSFORMER=0` keeps runs fast and deterministic by using the offline embedder.

## Project layout

```
app/
  ingestion.py      # Task 1: clean raw EHR exports
  fhir_mapping.py   # Task 2: FHIR R4 bundles
  summarization.py  # Task 3: AI summaries + cache
  search.py         # Task 4: embeddings + vector search
  pipeline.py       # End-to-end orchestration
  main.py           # Task 5: FastAPI app
  store.py          # SQLite + bundle persistence
data/               # Sample inputs (4 files, 24+ patients)
docs/
  WRITEUP.md        # 1-page submission write-up
  images/           # UI screenshots used in this README
frontend/           # Search UI (HTML + JS + Tailwind)
scripts/            # CLI pipeline runner + screenshot capture
tests/              # pytest suite
```

## Design decisions

- **Audit-first cleaning** — Every normalization, merge, conflict, and drop is recorded in an `AuditLog` and surfaced in the patient detail drawer, so no change happens silently.
- **Graceful degradation** — No LLM key falls back to the template summarizer; no sentence-transformers/Chroma falls back to a hashing embedder + NumPy store. The demo always runs.
- **FHIR validation gate** — Bundles round-trip through the `fhir.resources` R4B parser; failures are collected into a `ValidationReport` and exposed at `/validation`.
- **Fingerprint-based cache** — Summaries are keyed by `patient_id + SHA-256(record content)`, so re-runs skip patients whose records haven't changed.
- **Per-unit indexing** — Each document, lab aggregate, and AI summary is embedded as its own search unit, so resource-type and date filters work at retrieval time.
- **Deterministic offline embedder** — The hashing fallback uses a stable hash (not Python's salted `hash()`), so search results are reproducible across runs.

## Submission deliverables

| Deliverable | Location |
|-------------|----------|
| Source code | This repository |
| `requirements.txt` / `pyproject.toml` | Root |
| `README.md` | Setup + design decisions (this file) |
| Short write-up (≤1 page) | [`docs/WRITEUP.md`](docs/WRITEUP.md) |
| Runnable tests | `pytest` |

## Tradeoffs & future work

See [`docs/WRITEUP.md`](docs/WRITEUP.md) for the tradeoffs I made, the FHIR/clinical concepts I researched, how I validated AI summary quality, and what I'd improve with more time.

**Note:** All patient data here is synthetic. Don't commit real PHI or API keys.
