"""Task 4 semantic search tests (offline hashing embedder for determinism)."""
import time

from app.search import SearchUnit, SemanticSearch


def _units():
    data = [
        ("MRN-1", "Alice Adams", "DocumentReference", "radiology", "2026-01-10",
         "Chest CT", "Spiculated nodule in the right upper lobe suspicious for malignancy."),
        ("MRN-2", "Bob Brown", "DocumentReference", "progress_note", "2026-01-20",
         "Endocrine note", "Poorly controlled type 2 diabetes with elevated HbA1c."),
        ("MRN-3", "Cara Cruz", "DiagnosticReport", "lab_report", "2026-02-01",
         "Labs", "Creatinine 4.1 consistent with chronic kidney disease stage 4."),
        ("MRN-4", "Dan Diaz", "Summary", "ai_summary", None,
         "AI summary", "Patient with acute coronary syndrome and coronary artery stenosis."),
    ]
    return [
        SearchUnit(
            unit_id=f"u{i}", patient_id=p, patient_name=n, mrn=p,
            resource_type=rt, doc_type=dtp, date=date, title=title, text=text,
        )
        for i, (p, n, rt, dtp, date, title, text) in enumerate(data)
    ]


def _engine():
    eng = SemanticSearch(backend="numpy", prefer_transformer=False)
    eng.index(_units())
    return eng


def test_search_returns_relevant_top_result():
    eng = _engine()
    results = eng.search("lung mass cancer", top_k=3)
    assert results
    assert results[0].patient_id == "MRN-1"
    assert 0.0 <= results[0].score <= 1.0


def test_search_respects_top_k():
    eng = _engine()
    assert len(eng.search("patient", top_k=2)) <= 2


def test_filter_by_resource_type():
    eng = _engine()
    results = eng.search("kidney disease", resource_types=["DiagnosticReport"], top_k=5)
    assert results
    assert all(r.resource_type == "DiagnosticReport" for r in results)


def test_filter_by_date_range_excludes_out_of_range():
    eng = _engine()
    results = eng.search("diabetes", date_from="2026-01-15", date_to="2026-01-31", top_k=5)
    assert all(r.date is None or ("2026-01-15" <= r.date <= "2026-01-31") for r in results)
    # The January 20 note is in range; the January 10 CT is not.
    ids = {r.patient_id for r in results}
    assert "MRN-1" not in ids


def test_performance_under_two_seconds_for_50_records():
    eng = SemanticSearch(backend="numpy", prefer_transformer=False)
    units = []
    for i in range(50):
        units.append(
            SearchUnit(
                unit_id=f"p{i}", patient_id=f"MRN-{i}", patient_name=f"Patient {i}",
                mrn=f"MRN-{i}", resource_type="DocumentReference", doc_type="progress_note",
                date="2026-01-01", title=f"Note {i}",
                text=f"Clinical note number {i} about assorted symptoms and findings.",
            )
        )
    eng.index(units)
    start = time.perf_counter()
    eng.search("symptoms and findings", top_k=5)
    assert (time.perf_counter() - start) < 2.0


def test_chroma_backend_if_available():
    # Should not raise regardless of whether chromadb is installed.
    eng = SemanticSearch(backend="auto", prefer_transformer=False)
    eng.index(_units())
    results = eng.search("coronary artery disease", top_k=2)
    assert results
    assert eng.backend_name in ("chroma", "numpy")
