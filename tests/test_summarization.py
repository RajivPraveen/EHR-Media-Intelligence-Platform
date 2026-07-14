"""Task 3 summarization tests (template path + caching)."""
import datetime as dt

from app.models import (
    CleanDocument,
    CleanLab,
    CleanPatientRecord,
    Demographics,
    DocumentType,
    Gender,
)
from app.summarization import (
    DISCLAIMER,
    SummaryCache,
    Summarizer,
    record_fingerprint,
    template_summary,
)


def _record():
    return CleanPatientRecord(
        patient_id="MRN-7001",
        demographics=Demographics(
            mrn="MRN-7001", full_name="Grace Hall", dob=dt.date(1960, 3, 3),
            gender=Gender.female,
        ),
        documents=[
            CleanDocument(document_id="d1", type=DocumentType.radiology,
                          date=dt.date(2026, 2, 1), title="Chest CT",
                          text="Chief concern: cough. Spiculated nodule suspicious for malignancy.",
                          source="json:x"),
        ],
        labs=[CleanLab(name="CEA", value="12.5", unit="ng/mL",
                       date=dt.date(2026, 2, 2), flag="H")],
    )


def test_template_summary_structure_and_disclaimer():
    s = template_summary(_record())
    for key in ("chief_concern", "key_diagnoses", "recent_media",
                "flagged_anomalies", "narrative", "confidence"):
        assert key in s
    assert s["disclaimer"] == DISCLAIMER
    assert s["generated_by"] == "template"


def test_summary_under_200_words():
    s = template_summary(_record())
    assert s["word_count"] <= 200
    assert len(s["narrative"].split()) <= 200


def test_flagged_anomaly_detected():
    s = template_summary(_record())
    joined = " ".join(s["flagged_anomalies"]).lower()
    assert "malignancy" in joined or "cea" in joined


def test_fingerprint_changes_with_content():
    rec = _record()
    fp1 = record_fingerprint(rec)
    rec.documents[0].text += " New finding."
    fp2 = record_fingerprint(rec)
    assert fp1 != fp2


def test_cache_roundtrip(tmp_path):
    cache = SummaryCache(path=tmp_path / "cache.db")
    summarizer = Summarizer(cache=cache)
    rec = _record()

    first = summarizer.summarize(rec)
    assert first["cached"] is False
    second = summarizer.summarize(rec)
    assert second["cached"] is True
    assert second["narrative"] == first["narrative"]
    summarizer.close()
