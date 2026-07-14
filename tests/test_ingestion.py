"""Task 1 cleaning tests. Covers well beyond the required 3 edge cases."""
import datetime as dt

import pytest

from app.config import default_input_paths

from app.ingestion import (
    RawRecord,
    clean_name,
    clean_records,
    ingest_paths,
    normalize_gender,
    normalize_mrn,
    parse_date,
)
from app.models import AuditAction, Gender


# --------------------------------------------------------------------------- #
# Field-level helpers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2026-01-22", dt.date(2026, 1, 22)),
        ("01/22/2026", dt.date(2026, 1, 22)),
        ("2026/01/22", dt.date(2026, 1, 22)),
        ("Feb 10, 2026", dt.date(2026, 2, 10)),
        ("October 3, 1954", dt.date(1954, 10, 3)),
    ],
)
def test_parse_date_multiple_formats(raw, expected):
    parsed, note = parse_date(raw)
    assert parsed == expected


def test_parse_date_transposed_month_day_is_repaired():
    # Edge case: "1990-15-06" has an impossible month; day/month were swapped.
    parsed, note = parse_date("1990-15-06")
    assert parsed == dt.date(1990, 6, 15)
    assert note == "reordered ambiguous month/day"


def test_parse_date_unparseable_and_missing():
    assert parse_date("not-a-date") == (None, "unparseable")
    assert parse_date(None) == (None, None)
    assert parse_date("null") == (None, None)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("M", Gender.male), ("male", Gender.male), ("1", Gender.male),
        ("F", Gender.female), ("female", Gender.female), ("2", Gender.female),
        ("U", Gender.unknown), ("", Gender.unknown), ("weird", Gender.unknown),
    ],
)
def test_normalize_gender(raw, expected):
    assert normalize_gender(raw)[0] == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("MRN-1001", "MRN-1001"),
        ("1002", "MRN-1002"),
        ("MRN1002", "MRN-1002"),
        ("  mrn-1003 ", "MRN-1003"),
    ],
)
def test_normalize_mrn(raw, expected):
    assert normalize_mrn(raw)[0] == expected


def test_clean_name_variants():
    full, family, given = clean_name("Robert  Alan   Chen")
    assert full == "Robert Alan Chen"
    assert family == "Chen"
    assert given == ["Robert", "Alan"]

    full, family, given = clean_name("Gonzalez, Maria")
    assert full == "Maria Gonzalez"
    assert family == "Gonzalez"


# --------------------------------------------------------------------------- #
# Record-level cleaning edge cases
# --------------------------------------------------------------------------- #
def _doc(text="Some clinical note about chest pain.", dtype="progress_note", date="2026-01-01"):
    return {"type": dtype, "date": date, "title": "Note", "text": text}


def test_edge_case_duplicate_records_are_merged_and_docs_deduped():
    raw = [
        RawRecord(source="json:a", patient={"mrn": "1001", "name": "Jane Doe",
                                            "dob": "1980-01-01", "gender": "F"},
                  documents=[_doc()]),
        RawRecord(source="csv:b", patient={"mrn": "MRN1001", "name": "Jane Doe",
                                           "dob": "1980-01-01", "gender": "female"},
                  documents=[_doc()]),  # identical document -> deduped
    ]
    records = clean_records(raw)
    assert len(records) == 1
    rec = records[0]
    assert rec.patient_id == "MRN-1001"
    assert len(rec.documents) == 1  # duplicate dropped
    assert any(e.action == AuditAction.dropped for e in rec.audit_log.entries)
    assert set(rec.sources) == {"json:a", "csv:b"}


def test_edge_case_conflicting_identifiers_are_flagged():
    raw = [
        RawRecord(source="json:a", patient={"mrn": "2002", "name": "John Smith",
                                            "dob": "1975-05-05", "gender": "M"}),
        RawRecord(source="csv:b", patient={"mrn": "MRN-2002", "name": "Jonathan Smith",
                                           "dob": "1975-11-11", "gender": "M"}),
    ]
    records = clean_records(raw)
    assert len(records) == 1
    actions = {(e.field, e.action) for e in records[0].audit_log.entries}
    assert ("dob", AuditAction.conflict) in actions
    assert ("name", AuditAction.conflict) in actions
    # First-seen values are kept.
    assert records[0].demographics.dob == dt.date(1975, 5, 5)
    assert records[0].demographics.full_name == "John Smith"


def test_edge_case_missing_fields_are_imputed_and_audited():
    raw = [
        RawRecord(source="json:a", patient={"mrn": "3003", "name": "",
                                            "dob": None, "gender": ""},
                  documents=[_doc()]),
        RawRecord(source="csv:b", patient={"mrn": "3003", "name": "Ana Ruiz",
                                           "dob": "1990-02-02", "gender": "F"}),
    ]
    records = clean_records(raw)
    rec = records[0]
    # Placeholder name and unknown gender/DOB filled from second source.
    assert rec.demographics.full_name == "Ana Ruiz"
    assert rec.demographics.dob == dt.date(1990, 2, 2)
    assert rec.demographics.gender == Gender.female
    merged = {e.action for e in rec.audit_log.entries}
    assert AuditAction.merged in merged
    assert AuditAction.imputed in merged


def test_edge_case_record_without_mrn_is_dropped():
    raw = [RawRecord(source="json:a", patient={"mrn": None, "name": "No Id"})]
    records = clean_records(raw)
    assert records == []


def test_empty_documents_are_dropped():
    raw = [RawRecord(source="json:a", patient={"mrn": "4004", "name": "Kim Lee",
                                               "dob": "2000-01-01", "gender": "F"},
                     documents=[{"type": "note", "date": "2026-01-01", "title": "x", "text": "  "}])]
    records = clean_records(raw)
    assert records[0].documents == []
    assert any(e.action == AuditAction.dropped for e in records[0].audit_log.entries)


def test_full_sample_dataset_covers_many_specialties():
    """End-to-end ingest of all bundled data files yields a diverse patient panel."""
    records = ingest_paths(default_input_paths())
    ids = {r.patient_id for r in records}
    assert len(records) >= 20
    assert "MRN-1001" in ids  # cardiology
    assert "MRN-1002" in ids  # oncology
    assert "MRN-1015" in ids  # neurology / stroke
    assert "MRN-1021" in ids  # pulmonary embolism
    assert "MRN-1024" in ids  # placeholder name imputed from CSV
    # Ghost record without MRN must not appear.
    assert not any(r.demographics.full_name == "Ghost Patient" for r in records)
