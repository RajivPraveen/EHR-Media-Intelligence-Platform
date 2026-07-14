"""Task 2 FHIR R4 mapping + validation tests."""
import datetime as dt

from app.fhir_mapping import build_all_bundles, build_patient_bundle
from app.models import (
    CleanDocument,
    CleanLab,
    CleanPatientRecord,
    Demographics,
    DocumentType,
    Gender,
)


def _record():
    return CleanPatientRecord(
        patient_id="MRN-9001",
        demographics=Demographics(
            mrn="MRN-9001", full_name="Test Patient", family_name="Patient",
            given_names=["Test"], dob=dt.date(1970, 6, 15), gender=Gender.male,
        ),
        documents=[
            CleanDocument(document_id="d1", type=DocumentType.discharge_summary,
                          date=dt.date(2026, 1, 1), title="Discharge",
                          text="Patient admitted for chest pain.", source="json:x"),
            CleanDocument(document_id="d2", type=DocumentType.radiology,
                          date=dt.date(2026, 1, 2), title="Chest CT",
                          text="Nodule in right upper lobe.", source="json:x"),
        ],
        labs=[
            CleanLab(name="Troponin I", value="2.4", unit="ng/mL",
                     date=dt.date(2026, 1, 1), flag="H", reference_range="0-0.04"),
        ],
    )


def test_bundle_contains_required_resource_types():
    bundle = build_patient_bundle(_record())
    types = [e.resource.get_resource_type() for e in bundle.entry]
    assert "Patient" in types
    assert "DocumentReference" in types
    assert "DiagnosticReport" in types
    assert types.count("DocumentReference") == 2


def test_references_point_at_the_patient_and_encounter():
    record = _record()
    bundle = build_patient_bundle(record)
    for entry in bundle.entry:
        res = entry.resource
        rtype = res.get_resource_type()
        if rtype in ("DocumentReference", "DiagnosticReport", "Observation", "Encounter"):
            assert res.subject.reference == f"Patient/{record.patient_id}"
        if rtype == "DiagnosticReport":
            assert res.encounter.reference == f"Encounter/enc-{record.patient_id}"
            # DiagnosticReport references its Observation results.
            assert res.result and res.result[0].reference.startswith("Observation/")


def test_patient_resource_fields():
    bundle = build_patient_bundle(_record())
    patient = next(e.resource for e in bundle.entry
                   if e.resource.get_resource_type() == "Patient")
    assert patient.gender == "male"
    assert str(patient.birthDate) == "1970-06-15"
    assert patient.identifier[0].value == "MRN-9001"


def test_validation_report_passes_for_clean_records():
    records = [_record()]
    bundles, report = build_all_bundles(records)
    assert report.bundles_ok == 1
    assert report.bundles_failed == 0
    assert report.ok
    # Round-trips through the R4B parser.
    from fhir.resources.R4B.bundle import Bundle

    Bundle.model_validate(bundles[0][1].model_dump())


def test_bundle_is_json_serializable():
    bundle = build_patient_bundle(_record())
    dumped = bundle.model_dump_json()
    assert '"resourceType"' in dumped
    assert '"Bundle"' in dumped
