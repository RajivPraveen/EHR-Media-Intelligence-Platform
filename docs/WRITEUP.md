# EHR Media Intelligence — Write-up

**Rajiv Praveen · Onye 2026 AI Full-stack Internship Assessment**

## Overview

Clinicians lose time hunting through unstructured patient media — lab PDFs, imaging notes, discharge summaries — that sits outside the structured fields of an EHR. I built a pipeline that ingests those messy exports, cleans and normalizes them to **FHIR R4**, generates **AI clinical summaries**, and exposes everything through **natural-language search**, all behind a FastAPI backend and a Tailwind web UI.

The pipeline runs in five stages:

1. **Ingest & clean** — parse heterogeneous JSON/CSV/OCR exports and repair data-quality issues.
2. **Normalize** — map each cleaned record to validated FHIR R4 resources and bundles.
3. **Summarize** — produce a concise, structured clinical summary per patient.
4. **Index & search** — embed documents and summaries for semantic retrieval.
5. **Serve** — deliver search, patient detail, and bundle retrieval over a REST API and UI.

## Guiding principle: it should always run

The design goal I kept returning to was that a reviewer should be able to run the project with no API key and no GPU. Every "smart" component therefore has a dependable fallback:

- No LLM key → a deterministic, template-based summarizer.
- No sentence-transformers or Chroma → a hashing embedder with a NumPy cosine store.

The advanced path is an upgrade, never a prerequisite.

## Key tradeoffs

| Decision | Why | What I'd trade off |
|----------|-----|--------------------|
| **Template summaries by default** | Reproducible and testable out of the box; strictly grounded in source text | Less fluent than a live LLM |
| **Chroma with a NumPy fallback** | Persistence and metadata filtering for free | NumPy store won't scale past small datasets |
| **Single SQLite store** | Easy to inspect; satisfies the storage requirement | Production would split transactional storage from the vector index |
| **Per-patient collection bundles** | Keep FHIR validation simple | Real Epic integration would use document/transaction bundles tied to encounters |

## FHIR and clinical concepts I researched

FHIR was the steepest part of the learning curve. The main things I had to understand and get right:

- **Resource graph** — `DocumentReference` for unstructured media, `Observation` + `DiagnosticReport` for discrete labs, and `Encounter` as the join point, with everything referencing back through `subject` and `encounter`.
- **LOINC codes** — mapping document types (discharge summary, progress note, imaging, pathology) to representative LOINC codes.
- **Administrative gender** — normalizing the assortment of source gender codes to the FHIR `administrative-gender` value set.
- **Interpretation flags** — expressing abnormal-lab flags as `Observation.interpretation` using HL7 v3 interpretation codes.

## Validating the AI summaries

I wanted evidence the summaries were sound, not just a hope that they were, so I validated them four ways:

1. **Unit tests** — confirm the structure holds: required fields present, narrative under 200 words, disclaimer always included, anomalies detected, and the cache genuinely hits on re-runs.
2. **Grounding by construction** — the template path only surfaces diagnoses and anomalies found in the source text or flagged labs, and the LLM prompt explicitly forbids inventing findings.
3. **Confidence heuristic** — a summary's confidence is lowered when the audit log shows conflicts or a date of birth is missing, giving an honest signal that the source data was shaky.
4. **Manual spot-checks** — I searched high-stakes cases (lung nodule, stroke, pulmonary embolism, sepsis) and read the summaries myself to confirm each named the correct chief concern and cited the right media.

## What I'd improve with more time

- **Performance** — stream LLM responses and batch-summarize large patient panels so bigger datasets stay responsive.
- **Search quality** — move to hybrid retrieval (BM25 + embeddings with a cross-encoder reranker), and build an evaluation harness with clinician-labeled relevance judgments, since "it looks right to me" doesn't scale.
- **Clinical fidelity** — replace the synthetic encounter with real encounter timelines.
- **Security** — add role-based access control and PHI redaction in logs before this comes anywhere near real patient data.
