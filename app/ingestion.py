"""Task 1 - Data ingestion & cleaning.

Ingests heterogeneous EHR exports (JSON, CSV, plain-text OCR dumps), repairs
common data-quality problems, and emits a clean, validated intermediate
representation (:class:`~app.models.CleanPatientRecord`) with a per-record
audit log.

Data-quality issues handled:
  * missing fields (name, DOB, gender, patient identifiers)
  * inconsistent date formats (ISO, US, textual, transposed month/day)
  * duplicate records and duplicate documents
  * conflicting patient identifiers / demographics across sources
  * inconsistent gender codes and MRN formats
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dateutil import parser as dateutil_parser

from .models import (
    AuditAction,
    AuditLog,
    CleanDocument,
    CleanLab,
    CleanPatientRecord,
    Demographics,
    DocumentType,
    Gender,
)


# --------------------------------------------------------------------------- #
# Raw, source-agnostic record container
# --------------------------------------------------------------------------- #
@dataclass
class RawRecord:
    """A loosely-typed record straight from a source, before cleaning."""

    source: str
    patient: Dict[str, object] = field(default_factory=dict)
    documents: List[Dict[str, object]] = field(default_factory=list)
    labs: List[Dict[str, object]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Field-level cleaning helpers (pure functions, individually unit-tested)
# --------------------------------------------------------------------------- #
_GENDER_MAP = {
    "m": Gender.male,
    "male": Gender.male,
    "1": Gender.male,
    "f": Gender.female,
    "female": Gender.female,
    "2": Gender.female,
    "o": Gender.other,
    "other": Gender.other,
    "u": Gender.unknown,
    "unknown": Gender.unknown,
    "": Gender.unknown,
}

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d %b %Y",
    "%m/%d/%y",
)

_DOCTYPE_ALIASES = {
    "discharge_summary": DocumentType.discharge_summary,
    "discharge summary": DocumentType.discharge_summary,
    "progress_note": DocumentType.progress_note,
    "progress note": DocumentType.progress_note,
    "note": DocumentType.progress_note,
    "imaging_note": DocumentType.imaging_note,
    "imaging": DocumentType.imaging_note,
    "radiology": DocumentType.radiology,
    "pathology": DocumentType.pathology,
    "lab_report": DocumentType.lab_report,
    "lab": DocumentType.lab_report,
    "labs": DocumentType.lab_report,
}


def normalize_mrn(raw: object) -> Tuple[Optional[str], bool]:
    """Canonicalize an MRN to the ``MRN-<digits>`` form.

    Returns ``(canonical_or_None, changed)``.
    """
    if raw is None:
        return None, False
    text = str(raw).strip().upper()
    if not text:
        return None, False
    digits = re.sub(r"\D", "", text)
    if digits:
        canonical = f"MRN-{digits}"
    else:
        canonical = text
    return canonical, canonical != str(raw).strip()


def normalize_gender(raw: object) -> Tuple[Gender, bool]:
    """Map heterogeneous gender codes to the FHIR administrative-gender set."""
    if raw is None:
        return Gender.unknown, True
    key = str(raw).strip().lower()
    mapped = _GENDER_MAP.get(key)
    if mapped is None:
        return Gender.unknown, True
    return mapped, key not in (mapped.value, "")


def parse_date(raw: object) -> Tuple[Optional[dt.date], Optional[str]]:
    """Parse a date from many formats.

    Returns ``(date_or_None, note)`` where ``note`` explains any repair or the
    failure reason.
    """
    if raw is None:
        return None, None
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na"}:
        return None, None

    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).date(), None
        except ValueError:
            continue

    # Handle transposed ISO dates like "1990-15-06" (month/day swapped).
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", text)
    if m:
        year, a, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if a > 12 and 1 <= b <= 12:
            try:
                return dt.date(year, b, a), "reordered ambiguous month/day"
            except ValueError:
                pass

    try:
        return dateutil_parser.parse(text, dayfirst=False).date(), "loose-parsed"
    except (ValueError, OverflowError, TypeError):
        return None, "unparseable"


def clean_name(raw: object) -> Tuple[str, Optional[str], List[str]]:
    """Return ``(full_name, family_name, given_names)`` from a messy name."""
    if raw is None:
        return "", None, []
    text = re.sub(r"\s+", " ", str(raw).strip())
    if not text:
        return "", None, []
    # "Last, First Middle" -> "First Middle Last"
    if "," in text:
        family, _, given = text.partition(",")
        family = family.strip()
        given_list = given.split()
        full = " ".join(given_list + [family]).strip()
        return full, family or None, given_list
    parts = text.split()
    if len(parts) == 1:
        return text, parts[0], []
    return text, parts[-1], parts[:-1]


def normalize_phone(raw: object) -> Optional[str]:
    if raw is None:
        return None
    digits = re.sub(r"\D", "", str(raw))
    if len(digits) == 10:
        return f"({digits[0:3]}) {digits[3:6]}-{digits[6:]}"
    if len(digits) == 11 and digits.startswith("1"):
        d = digits[1:]
        return f"+1 ({d[0:3]}) {d[3:6]}-{d[6:]}"
    return str(raw).strip() or None


def normalize_doctype(raw: object) -> DocumentType:
    if raw is None:
        return DocumentType.other
    key = str(raw).strip().lower()
    return _DOCTYPE_ALIASES.get(key, DocumentType.other)


def _hash_id(*parts: object) -> str:
    joined = "|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Source loaders
# --------------------------------------------------------------------------- #
def load_json_records(path: Path) -> List[RawRecord]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = f"json:{path.name}"
    records = payload.get("records", payload) if isinstance(payload, dict) else payload
    out: List[RawRecord] = []
    for rec in records:
        out.append(
            RawRecord(
                source=source,
                patient=dict(rec.get("patient", {})),
                documents=list(rec.get("documents", [])),
                labs=list(rec.get("labs", [])),
            )
        )
    return out


def load_csv_records(path: Path) -> List[RawRecord]:
    path = Path(path)
    source = f"csv:{path.name}"
    out: List[RawRecord] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            patient = {
                "mrn": row.get("mrn"),
                "name": row.get("patient_name"),
                "dob": row.get("dob"),
                "gender": row.get("gender"),
            }
            documents = []
            text = (row.get("text") or "").strip()
            if text:
                documents.append(
                    {
                        "type": row.get("record_type"),
                        "date": row.get("record_date"),
                        "title": row.get("title"),
                        "text": text,
                    }
                )
            out.append(RawRecord(source=source, patient=patient, documents=documents))
    return out


def load_text_records(path: Path) -> List[RawRecord]:
    """Parse the block-structured OCR lab dump."""
    path = Path(path)
    source = f"text:{path.name}"
    raw = path.read_text(encoding="utf-8")
    # Strip comment lines, then split on runs of '=' delimiters.
    lines = [ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")]
    blocks = re.split(r"^=+\s*$", "\n".join(lines), flags=re.MULTILINE)

    out: List[RawRecord] = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        fields: Dict[str, str] = {}
        report_lines: List[str] = []
        in_report = False
        for line in block.splitlines():
            if in_report:
                report_lines.append(line)
                continue
            key, sep, value = line.partition(":")
            if not sep:
                continue
            key_norm = key.strip().lower()
            if key_norm == "report":
                in_report = True
                if value.strip():
                    report_lines.append(value.strip())
            else:
                fields[key_norm] = value.strip()

        text = " ".join(l.strip() for l in report_lines).strip()
        patient = {
            "mrn": fields.get("mrn"),
            "name": fields.get("patient"),
            "dob": fields.get("dob"),
            "gender": fields.get("sex"),
        }
        documents = []
        if text:
            documents.append(
                {
                    "type": fields.get("type"),
                    "date": fields.get("date"),
                    "title": fields.get("title"),
                    "text": text,
                }
            )
        out.append(RawRecord(source=source, patient=patient, documents=documents))
    return out


def load_any(path: Path) -> List[RawRecord]:
    """Dispatch to the right loader based on file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json_records(path)
    if suffix == ".csv":
        return load_csv_records(path)
    if suffix in (".txt", ".text"):
        return load_text_records(path)
    raise ValueError(f"Unsupported input format: {suffix}")


# --------------------------------------------------------------------------- #
# Cleaning + normalization into the canonical representation
# --------------------------------------------------------------------------- #
def _clean_documents(
    raw_docs: List[Dict[str, object]],
    patient_id: str,
    source: str,
    audit: AuditLog,
) -> List[CleanDocument]:
    docs: List[CleanDocument] = []
    seen: set = set()
    for raw in raw_docs:
        text = str(raw.get("text") or "").strip()
        if not text:
            audit.add("document", AuditAction.dropped, "empty document text", source=source)
            continue
        dtype = normalize_doctype(raw.get("type"))
        date, note = parse_date(raw.get("date"))
        if note == "unparseable":
            audit.add(
                "document.date",
                AuditAction.flagged,
                f"could not parse document date {raw.get('date')!r}",
                old=raw.get("date"),
                source=source,
            )
        elif note:
            audit.add(
                "document.date",
                AuditAction.normalized,
                note,
                old=raw.get("date"),
                new=date,
                source=source,
            )
        title = str(raw.get("title") or dtype.value.replace("_", " ").title()).strip()
        dedup_key = (dtype, date, text)
        if dedup_key in seen:
            audit.add(
                "document",
                AuditAction.dropped,
                f"duplicate document ({dtype.value})",
                source=source,
            )
            continue
        seen.add(dedup_key)
        docs.append(
            CleanDocument(
                document_id=_hash_id(patient_id, dtype.value, date, text),
                type=dtype,
                date=date,
                title=title,
                text=text,
                source=source,
            )
        )
    return docs


def _clean_labs(
    raw_labs: List[Dict[str, object]], source: str, audit: AuditLog
) -> List[CleanLab]:
    labs: List[CleanLab] = []
    seen: set = set()
    for raw in raw_labs:
        name = str(raw.get("name") or "").strip()
        if not name:
            audit.add("lab", AuditAction.dropped, "lab without a name", source=source)
            continue
        date, note = parse_date(raw.get("date"))
        if note and note != "unparseable":
            audit.add("lab.date", AuditAction.normalized, note, new=date, source=source)
        key = (name.lower(), str(raw.get("value")), date)
        if key in seen:
            audit.add("lab", AuditAction.dropped, f"duplicate lab {name}", source=source)
            continue
        seen.add(key)
        flag = raw.get("flag")
        labs.append(
            CleanLab(
                name=name,
                value=None if raw.get("value") is None else str(raw.get("value")).strip(),
                unit=(str(raw.get("unit")).strip() if raw.get("unit") else None),
                date=date,
                flag=(str(flag).strip().upper() if flag else None),
                reference_range=(
                    str(raw.get("reference")).strip() if raw.get("reference") else None
                ),
            )
        )
    return labs


def _build_demographics(
    raw_patient: Dict[str, object], source: str, audit: AuditLog
) -> Optional[Demographics]:
    mrn, mrn_changed = normalize_mrn(raw_patient.get("mrn"))
    if mrn is None:
        audit.add(
            "mrn",
            AuditAction.dropped,
            "record dropped: no patient identifier (MRN)",
            source=source,
        )
        return None
    if mrn_changed:
        audit.add(
            "mrn",
            AuditAction.normalized,
            "standardized MRN format",
            old=raw_patient.get("mrn"),
            new=mrn,
            source=source,
        )

    full_name, family, given = clean_name(raw_patient.get("name"))
    if not full_name or full_name.lower() in {"unknown", "unknown patient"}:
        audit.add(
            "name",
            AuditAction.imputed,
            "missing patient name; defaulted to placeholder",
            old=raw_patient.get("name"),
            new="Unknown Patient",
            source=source,
        )
        full_name, family, given = "Unknown Patient", "Patient", ["Unknown"]

    dob, note = parse_date(raw_patient.get("dob"))
    if raw_patient.get("dob") and note == "unparseable":
        audit.add(
            "dob",
            AuditAction.flagged,
            f"unparseable DOB {raw_patient.get('dob')!r}",
            old=raw_patient.get("dob"),
            source=source,
        )
    elif note and note != "unparseable":
        audit.add(
            "dob", AuditAction.normalized, note, old=raw_patient.get("dob"), new=dob, source=source
        )
    if dob is None and not raw_patient.get("dob"):
        audit.add("dob", AuditAction.flagged, "missing date of birth", source=source)

    gender, gender_changed = normalize_gender(raw_patient.get("gender"))
    if gender_changed:
        action = (
            AuditAction.defaulted
            if gender is Gender.unknown and raw_patient.get("gender") not in (None, "")
            else AuditAction.normalized
        )
        audit.add(
            "gender",
            action,
            "normalized gender code to FHIR value set",
            old=raw_patient.get("gender"),
            new=gender.value,
            source=source,
        )

    return Demographics(
        mrn=mrn,
        full_name=full_name,
        family_name=family,
        given_names=given,
        dob=dob,
        gender=gender,
        phone=normalize_phone(raw_patient.get("phone")),
    )


def _merge_demographics(
    base: Demographics, incoming: Demographics, audit: AuditLog, source: str
) -> Demographics:
    """Merge a second sighting of the same patient, recording conflicts."""
    data = base.model_dump()

    # Impute a real name over a placeholder.
    if base.full_name == "Unknown Patient" and incoming.full_name != "Unknown Patient":
        data.update(
            full_name=incoming.full_name,
            family_name=incoming.family_name,
            given_names=incoming.given_names,
        )
        audit.add("name", AuditAction.merged, "filled placeholder name from another source",
                  new=incoming.full_name, source=source)
    elif (
        incoming.full_name not in ("Unknown Patient", base.full_name)
        and base.full_name != "Unknown Patient"
    ):
        audit.add(
            "name",
            AuditAction.conflict,
            "differing patient names for same MRN; kept first",
            old=base.full_name,
            new=incoming.full_name,
            source=source,
        )

    # DOB: impute if missing, flag conflict if contradictory.
    if base.dob is None and incoming.dob is not None:
        data["dob"] = incoming.dob
        audit.add("dob", AuditAction.merged, "imputed DOB from another source",
                  new=incoming.dob, source=source)
    elif base.dob and incoming.dob and base.dob != incoming.dob:
        audit.add(
            "dob",
            AuditAction.conflict,
            "conflicting DOB for same MRN; kept first",
            old=base.dob,
            new=incoming.dob,
            source=source,
        )

    # Gender: fill unknowns, flag genuine conflicts.
    if base.gender is Gender.unknown and incoming.gender is not Gender.unknown:
        data["gender"] = incoming.gender
        audit.add("gender", AuditAction.merged, "filled unknown gender from another source",
                  new=incoming.gender.value, source=source)
    elif (
        incoming.gender is not Gender.unknown
        and base.gender is not Gender.unknown
        and base.gender != incoming.gender
    ):
        audit.add(
            "gender",
            AuditAction.conflict,
            "conflicting gender for same MRN; kept first",
            old=base.gender.value,
            new=incoming.gender.value,
            source=source,
        )

    if base.phone is None and incoming.phone:
        data["phone"] = incoming.phone

    return Demographics(**data)


def clean_records(raw_records: List[RawRecord]) -> List[CleanPatientRecord]:
    """Clean, deduplicate and merge raw records into canonical patient records.

    Records are grouped by canonical MRN; multiple sightings of the same patient
    are merged, with conflicts surfaced in the audit log.
    """
    patients: "OrderedDict[str, CleanPatientRecord]" = OrderedDict()

    for raw in raw_records:
        audit = AuditLog()
        demo = _build_demographics(raw.patient, raw.source, audit)
        if demo is None:
            continue
        patient_id = demo.mrn
        docs = _clean_documents(raw.documents, patient_id, raw.source, audit)
        labs = _clean_labs(raw.labs, raw.source, audit)

        if patient_id not in patients:
            patients[patient_id] = CleanPatientRecord(
                patient_id=patient_id,
                demographics=demo,
                documents=docs,
                labs=labs,
                sources=[raw.source],
                audit_log=audit,
            )
            continue

        # Merge into existing patient.
        existing = patients[patient_id]
        existing.audit_log.entries.extend(audit.entries)
        existing.demographics = _merge_demographics(
            existing.demographics, demo, existing.audit_log, raw.source
        )
        if raw.source not in existing.sources:
            existing.sources.append(raw.source)

        existing_doc_keys = {(d.type, d.date, d.text) for d in existing.documents}
        for doc in docs:
            key = (doc.type, doc.date, doc.text)
            if key in existing_doc_keys:
                existing.audit_log.add(
                    "document",
                    AuditAction.dropped,
                    f"duplicate document across sources ({doc.type.value})",
                    source=raw.source,
                )
                continue
            existing_doc_keys.add(key)
            existing.documents.append(doc)

        existing_lab_keys = {(l.name.lower(), l.value, l.date) for l in existing.labs}
        for lab in labs:
            key = (lab.name.lower(), lab.value, lab.date)
            if key not in existing_lab_keys:
                existing_lab_keys.add(key)
                existing.labs.append(lab)

    return list(patients.values())


def ingest_paths(paths: List[Path]) -> List[CleanPatientRecord]:
    """High-level entry point: load every path and clean into patient records."""
    raw: List[RawRecord] = []
    for p in paths:
        raw.extend(load_any(Path(p)))
    return clean_records(raw)
