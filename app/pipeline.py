"""End-to-end pipeline orchestration (Tasks 1-4).

ingest -> clean -> FHIR bundles -> validate/store -> summarize -> index for search.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .config import DATA_DIR, default_input_paths, settings
from .fhir_mapping import build_all_bundles
from .ingestion import ingest_paths
from .models import CleanPatientRecord
from .search import SearchUnit, SemanticSearch
from .store import Store
from .summarization import Summarizer


@dataclass
class PipelineResult:
    records: List[CleanPatientRecord]
    validation_report: object
    summaries: Dict[str, Dict] = field(default_factory=dict)
    store: Optional[Store] = None
    search: Optional[SemanticSearch] = None
    search_units: int = 0


def _bundle_resource_types(bundle) -> Dict[str, str]:
    """Map each resource id -> resource type, for record indexing."""
    out = {}
    for entry in bundle.entry or []:
        res = entry.resource
        out[res.id] = res.get_resource_type()
    return out


def build_search_units(record: CleanPatientRecord, summary: Optional[Dict]) -> List[SearchUnit]:
    demo = record.demographics
    units: List[SearchUnit] = []

    for doc in record.documents:
        units.append(
            SearchUnit(
                unit_id=f"doc-{doc.document_id}",
                patient_id=record.patient_id,
                patient_name=demo.full_name,
                mrn=demo.mrn,
                resource_type="DocumentReference",
                doc_type=doc.type.value,
                date=doc.date.isoformat() if doc.date else None,
                title=doc.title,
                text=doc.text,
            )
        )

    if record.labs:
        latest = max((l.date for l in record.labs if l.date), default=None)
        lab_text = "; ".join(
            f"{l.name}: {l.value or ''} {l.unit or ''}".strip()
            + (f" ({l.flag})" if l.flag else "")
            for l in record.labs
        )
        units.append(
            SearchUnit(
                unit_id=f"dr-{record.patient_id}",
                patient_id=record.patient_id,
                patient_name=demo.full_name,
                mrn=demo.mrn,
                resource_type="DiagnosticReport",
                doc_type="lab_report",
                date=latest.isoformat() if latest else None,
                title="Laboratory results",
                text=lab_text,
            )
        )

    if summary:
        summary_text = " ".join(
            [
                summary.get("narrative", ""),
                "Diagnoses: " + ", ".join(summary.get("key_diagnoses", [])),
                "Anomalies: " + ", ".join(summary.get("flagged_anomalies", [])),
            ]
        ).strip()
        units.append(
            SearchUnit(
                unit_id=f"sum-{record.patient_id}",
                patient_id=record.patient_id,
                patient_name=demo.full_name,
                mrn=demo.mrn,
                resource_type="Summary",
                doc_type="ai_summary",
                date=None,
                title="AI Clinical Summary",
                text=summary_text,
            )
        )
    return units


def run_pipeline(
    inputs: Optional[List[Path]] = None,
    *,
    use_summary_cache: bool = True,
    prefer_transformer: Optional[bool] = None,
    search_backend: str = "auto",
    persist: bool = True,
) -> PipelineResult:
    settings.ensure_dirs()
    if prefer_transformer is None:
        prefer_transformer = os.getenv("EHR_PREFER_TRANSFORMER", "1") == "1"
    if inputs is None:
        inputs = default_input_paths()
        if not inputs:
            raise FileNotFoundError(f"no input files found under {DATA_DIR}")

    records = ingest_paths([Path(p) for p in inputs])
    bundles, report = build_all_bundles(records)
    bundle_by_id = {pid: b for pid, b in bundles}

    store = Store() if persist else None
    summarizer = Summarizer()
    search = SemanticSearch(backend=search_backend, prefer_transformer=prefer_transformer)

    summaries: Dict[str, Dict] = {}
    all_units: List[SearchUnit] = []

    for record in records:
        summary = summarizer.summarize(record, use_cache=use_summary_cache)
        summaries[record.patient_id] = summary

        if store is not None:
            store.upsert_patient(record)
            store.save_bundle(record.patient_id, bundle_by_id[record.patient_id])
            store.save_summary(
                record.patient_id,
                summary,
                summary.get("model", "unknown"),
                summary.get("fingerprint", ""),
            )
            rows = []
            for u in build_search_units(record, summary):
                rows.append((u.unit_id, u.resource_type, u.doc_type, u.date, u.title, u.text))
            store.replace_records(record.patient_id, rows)

        all_units.extend(build_search_units(record, summary))

    indexed = search.index(all_units, reset=True)
    summarizer.close()

    return PipelineResult(
        records=records,
        validation_report=report,
        summaries=summaries,
        store=store,
        search=search,
        search_units=indexed,
    )
