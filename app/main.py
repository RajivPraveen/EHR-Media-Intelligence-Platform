"""FastAPI application: semantic search API + patient/summary endpoints.

Endpoints
  GET  /health                 - liveness + backend info
  GET  /meta                   - pipeline stats (patients, providers, backends)
  GET  /validation             - FHIR bundle validation report
  POST /search                 - natural-language search over all records
  GET  /search                 - same as POST, via query parameters
  GET  /patients               - list all patients
  GET  /patients/{id}          - patient detail (summary + linked FHIR resources)
  GET  /patients/{id}/bundle   - raw FHIR R4 bundle
  GET  /                        - clinician-facing web UI
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT, settings
from .pipeline import PipelineResult, run_pipeline

FRONTEND_DIR = PROJECT_ROOT / "frontend"

VALID_RESOURCE_TYPES = ["DocumentReference", "DiagnosticReport", "Summary", "Patient"]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Free-text clinical query")
    top_k: int = Field(5, ge=1, le=50)
    resource_types: Optional[List[str]] = Field(
        None, description="Filter by FHIR resource type"
    )
    date_from: Optional[str] = Field(None, description="ISO date lower bound (inclusive)")
    date_to: Optional[str] = Field(None, description="ISO date upper bound (inclusive)")


class SearchHit(BaseModel):
    patient_id: str
    patient_name: str
    mrn: str
    resource_type: str
    doc_type: str
    date: Optional[str]
    title: str
    snippet: str
    score: float
    summary_snippet: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    count: int
    took_ms: float
    results: List[SearchHit]


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = run_pipeline()
        yield
        result: PipelineResult = app.state.pipeline
        if result.store is not None:
            result.store.close()

    app = FastAPI(
        title="EHR Media Intelligence Platform",
        version="1.0.0",
        description="Ingest, FHIR-normalize, summarize and semantically search EHR media.",
        lifespan=lifespan,
    )

    def pipeline() -> PipelineResult:
        return app.state.pipeline

    def _run_search(
        query: str,
        top_k: int = 5,
        resource_types: Optional[List[str]] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> SearchResponse:
        p = pipeline()
        if resource_types:
            bad = [rt for rt in resource_types if rt not in VALID_RESOURCE_TYPES]
            if bad:
                raise HTTPException(400, f"invalid resource_types: {bad}")
        started = time.perf_counter()
        hits = p.search.search(
            query,
            top_k=top_k,
            resource_types=resource_types,
            date_from=date_from,
            date_to=date_to,
        )
        took_ms = (time.perf_counter() - started) * 1000

        results = []
        for h in hits:
            summary = p.summaries.get(h.patient_id, {})
            results.append(
                SearchHit(
                    patient_id=h.patient_id,
                    patient_name=h.patient_name,
                    mrn=h.mrn,
                    resource_type=h.resource_type,
                    doc_type=h.doc_type,
                    date=h.date,
                    title=h.title,
                    snippet=h.snippet,
                    score=h.score,
                    summary_snippet=summary.get("narrative"),
                )
            )
        return SearchResponse(
            query=query, count=len(results), took_ms=round(took_ms, 2), results=results
        )

    @app.get("/health")
    def health():
        p = pipeline()
        return {
            "status": "ok",
            "patients": len(p.records),
            "search_units": p.search_units,
            "embedder": getattr(p.search.embedder, "name", "unknown"),
            "search_backend": p.search.backend_name,
        }

    @app.get("/meta")
    def meta():
        p = pipeline()
        return {
            "patients": len(p.records),
            "search_units": p.search_units,
            "llm_provider": settings.llm_provider,
            "embedder": getattr(p.search.embedder, "name", "unknown"),
            "search_backend": p.search.backend_name,
            "resource_types": VALID_RESOURCE_TYPES,
            "validation": {
                "bundles_ok": p.validation_report.bundles_ok,
                "bundles_failed": p.validation_report.bundles_failed,
                "issues": len(p.validation_report.issues),
            },
        }

    @app.get("/validation")
    def validation():
        p = pipeline()
        report = p.validation_report
        return {
            "ok": report.ok,
            "bundles_ok": report.bundles_ok,
            "bundles_failed": report.bundles_failed,
            "issues": [
                {
                    "patient_id": i.patient_id,
                    "resource_type": i.resource_type,
                    "message": i.message,
                }
                for i in report.issues
            ],
            "report_text": report.render(),
        }

    @app.post("/search", response_model=SearchResponse)
    def search_post(req: SearchRequest):
        return _run_search(
            req.query,
            top_k=req.top_k,
            resource_types=req.resource_types,
            date_from=req.date_from,
            date_to=req.date_to,
        )

    @app.get("/search", response_model=SearchResponse)
    def search_get(
        query: str = Query(..., min_length=1, description="Free-text clinical query"),
        top_k: int = Query(5, ge=1, le=50),
        resource_types: Optional[List[str]] = Query(None, description="FHIR resource type filter"),
        date_from: Optional[str] = Query(None, description="ISO date lower bound"),
        date_to: Optional[str] = Query(None, description="ISO date upper bound"),
    ):
        return _run_search(query, top_k, resource_types, date_from, date_to)

    @app.get("/patients")
    def list_patients():
        p = pipeline()
        out = []
        for rec in p.records:
            demo = rec.demographics
            out.append(
                {
                    "patient_id": rec.patient_id,
                    "mrn": demo.mrn,
                    "name": demo.full_name,
                    "dob": demo.dob.isoformat() if demo.dob else None,
                    "gender": demo.gender.value,
                    "documents": len(rec.documents),
                    "labs": len(rec.labs),
                    "has_warnings": rec.has_warnings,
                }
            )
        return {"count": len(out), "patients": out}

    @app.get("/patients/{patient_id}")
    def patient_detail(patient_id: str):
        p = pipeline()
        rec = next((r for r in p.records if r.patient_id == patient_id), None)
        if rec is None:
            raise HTTPException(404, f"patient {patient_id} not found")

        bundle = p.store.get_bundle(patient_id) if p.store else None
        linked = []
        if bundle:
            for entry in bundle.get("entry", []):
                res = entry.get("resource", {})
                linked.append(
                    {
                        "resource_type": res.get("resourceType"),
                        "id": res.get("id"),
                        "title": _resource_title(res),
                        "date": _resource_date(res),
                    }
                )

        demo = rec.demographics
        return {
            "patient_id": rec.patient_id,
            "demographics": {
                "mrn": demo.mrn,
                "name": demo.full_name,
                "dob": demo.dob.isoformat() if demo.dob else None,
                "gender": demo.gender.value,
                "phone": demo.phone,
            },
            "sources": rec.sources,
            "has_warnings": rec.has_warnings,
            "audit_log": [e.model_dump(mode="json") for e in rec.audit_log.entries],
            "summary": p.summaries.get(patient_id),
            "linked_resources": linked,
        }

    @app.get("/patients/{patient_id}/bundle")
    def patient_bundle(patient_id: str):
        p = pipeline()
        bundle = p.store.get_bundle(patient_id) if p.store else None
        if bundle is None:
            raise HTTPException(404, f"bundle for {patient_id} not found")
        return bundle

    # ------------------------------------------------------------------ frontend
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/")
        def index():
            index_file = FRONTEND_DIR / "index.html"
            if index_file.exists():
                return FileResponse(str(index_file))
            raise HTTPException(404, "frontend not built")

    return app


def _resource_title(res: dict) -> str:
    rtype = res.get("resourceType")
    if rtype == "Patient":
        names = res.get("name", [])
        return names[0].get("text", "Patient") if names else "Patient"
    if rtype == "DocumentReference":
        return (res.get("type", {}) or {}).get("text", "Document")
    if rtype == "DiagnosticReport":
        return (res.get("code", {}) or {}).get("text", "Diagnostic Report")
    if rtype == "Observation":
        return (res.get("code", {}) or {}).get("text", "Observation")
    if rtype == "Encounter":
        return "Encounter"
    return rtype or "Resource"


def _resource_date(res: dict) -> Optional[str]:
    for key in ("date", "effectiveDateTime", "birthDate"):
        if res.get(key):
            return str(res[key])[:10]
    return None


app = create_app()
