"""Task 2 - FHIR R4 normalization.

Maps :class:`~app.models.CleanPatientRecord` instances to valid HL7 FHIR R4
resources (via ``fhir.resources`` R4B) and assembles a per-patient
``Bundle``. Produces:

  * ``Patient``
  * ``Encounter``            (so documents/reports can reference an encounter)
  * ``DocumentReference``    (one per unstructured document)
  * ``DiagnosticReport``     (per patient, summarizing discrete labs)
  * ``Observation``          (one per discrete lab, referenced by the report)

All resources are validated on construction; validation problems are collected
into a :class:`ValidationReport` rather than raising.
"""
from __future__ import annotations

import base64
import datetime as dt
from dataclasses import dataclass, field
from typing import List, Optional

from pydantic import ValidationError

from fhir.resources.R4B.attachment import Attachment
from fhir.resources.R4B.bundle import Bundle, BundleEntry
from fhir.resources.R4B.codeableconcept import CodeableConcept
from fhir.resources.R4B.coding import Coding
from fhir.resources.R4B.diagnosticreport import DiagnosticReport
from fhir.resources.R4B.documentreference import (
    DocumentReference,
    DocumentReferenceContent,
    DocumentReferenceContext,
)
from fhir.resources.R4B.encounter import Encounter
from fhir.resources.R4B.humanname import HumanName
from fhir.resources.R4B.identifier import Identifier
from fhir.resources.R4B.observation import Observation
from fhir.resources.R4B.patient import Patient
from fhir.resources.R4B.reference import Reference

from .models import CleanPatientRecord, DocumentType

MRN_SYSTEM = "urn:oid:2.16.840.1.113883.19.5"  # example hospital MRN namespace
LOINC = "http://loinc.org"

# Rough LOINC document-type codes for the categories we handle.
_DOCTYPE_LOINC = {
    DocumentType.discharge_summary: ("18842-5", "Discharge summary"),
    DocumentType.progress_note: ("11506-3", "Progress note"),
    DocumentType.imaging_note: ("18748-4", "Diagnostic imaging study"),
    DocumentType.radiology: ("18748-4", "Diagnostic imaging study"),
    DocumentType.pathology: ("11526-1", "Pathology study"),
    DocumentType.lab_report: ("11502-2", "Laboratory report"),
    DocumentType.other: ("34109-9", "Note"),
}

# Document categories that clinically represent diagnostic results.
_DIAGNOSTIC_DOCTYPES = {
    DocumentType.imaging_note,
    DocumentType.radiology,
    DocumentType.pathology,
    DocumentType.lab_report,
}


@dataclass
class ValidationIssue:
    patient_id: str
    resource_type: str
    message: str


@dataclass
class ValidationReport:
    issues: List[ValidationIssue] = field(default_factory=list)
    bundles_ok: int = 0
    bundles_failed: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def add(self, patient_id: str, resource_type: str, message: str) -> None:
        self.issues.append(ValidationIssue(patient_id, resource_type, message))

    def render(self) -> str:
        lines = [
            "FHIR R4 Validation Report",
            "=" * 40,
            f"Bundles OK:     {self.bundles_ok}",
            f"Bundles failed: {self.bundles_failed}",
            f"Issues:         {len(self.issues)}",
        ]
        for issue in self.issues:
            lines.append(f"  [{issue.patient_id}] {issue.resource_type}: {issue.message}")
        return "\n".join(lines)


def _to_instant(date: Optional[dt.date]) -> Optional[str]:
    if date is None:
        return None
    return f"{date.isoformat()}T00:00:00+00:00"


def _b64_text(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _patient_reference(record: CleanPatientRecord) -> Reference:
    return Reference(
        reference=f"Patient/{record.patient_id}",
        display=record.demographics.full_name,
    )


def build_patient_resource(record: CleanPatientRecord) -> Patient:
    demo = record.demographics
    name = HumanName(text=demo.full_name)
    if demo.family_name:
        name.family = demo.family_name
    if demo.given_names:
        name.given = demo.given_names

    patient = Patient(
        id=record.patient_id,
        identifier=[Identifier(system=MRN_SYSTEM, value=demo.mrn)],
        name=[name],
        gender=demo.gender.value,
    )
    if demo.dob is not None:
        patient.birthDate = demo.dob
    return patient


def build_encounter_resource(record: CleanPatientRecord) -> Encounter:
    return Encounter(
        id=f"enc-{record.patient_id}",
        status="finished",
        class_fhir=Coding(
            system="http://terminology.hl7.org/CodeSystem/v3-ActCode",
            code="AMB",
            display="ambulatory",
        ),
        subject=_patient_reference(record),
    )


def build_document_reference(
    record: CleanPatientRecord, document, encounter_ref: Reference
) -> DocumentReference:
    code, display = _DOCTYPE_LOINC.get(document.type, _DOCTYPE_LOINC[DocumentType.other])
    attachment = Attachment(
        contentType="text/plain",
        data=_b64_text(document.text),
        title=document.title,
    )
    content = DocumentReferenceContent(attachment=attachment)

    doc_ref = DocumentReference(
        id=f"doc-{document.document_id}",
        status="current",
        type=CodeableConcept(
            coding=[Coding(system=LOINC, code=code, display=display)],
            text=document.title,
        ),
        category=[
            CodeableConcept(
                coding=[
                    Coding(
                        system="http://hl7.org/fhir/ValueSet/document-classcodes",
                        code=document.type.value,
                        display=document.type.value.replace("_", " ").title(),
                    )
                ]
            )
        ],
        subject=_patient_reference(record),
        content=[content],
        context=DocumentReferenceContext(encounter=[encounter_ref]),
    )
    if document.date is not None:
        doc_ref.date = _to_instant(document.date)
    return doc_ref


def build_lab_observation(record: CleanPatientRecord, lab) -> Observation:
    obs = Observation(
        id=f"obs-{record.patient_id}-{abs(hash((lab.name, lab.value, str(lab.date)))) % (10**8)}",
        status="final",
        code=CodeableConcept(text=lab.name),
        subject=_patient_reference(record),
    )
    if lab.value is not None:
        obs.valueString = f"{lab.value}{(' ' + lab.unit) if lab.unit else ''}".strip()
    if lab.date is not None:
        obs.effectiveDateTime = _to_instant(lab.date)
    if lab.flag:
        obs.interpretation = [
            CodeableConcept(
                coding=[
                    Coding(
                        system="http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                        code=lab.flag,
                    )
                ]
            )
        ]
    return obs


def build_diagnostic_report(
    record: CleanPatientRecord,
    observations: List[Observation],
    encounter_ref: Reference,
) -> DiagnosticReport:
    latest = max(
        (lab.date for lab in record.labs if lab.date is not None),
        default=None,
    )
    conclusion_bits = []
    for lab in record.labs:
        piece = lab.name
        if lab.value:
            piece += f": {lab.value}{(' ' + lab.unit) if lab.unit else ''}"
        if lab.flag:
            piece += f" ({lab.flag})"
        conclusion_bits.append(piece)

    report = DiagnosticReport(
        id=f"dr-{record.patient_id}",
        status="final",
        code=CodeableConcept(
            coding=[Coding(system=LOINC, code="11502-2", display="Laboratory report")],
            text="Laboratory results",
        ),
        subject=_patient_reference(record),
        encounter=encounter_ref,
        result=[Reference(reference=f"Observation/{obs.id}") for obs in observations],
    )
    if latest is not None:
        report.effectiveDateTime = _to_instant(latest)
    if conclusion_bits:
        report.conclusion = "; ".join(conclusion_bits)
    return report


def _entry(resource) -> BundleEntry:
    rtype = resource.get_resource_type()
    return BundleEntry(fullUrl=f"{rtype}/{resource.id}", resource=resource)


def build_patient_bundle(
    record: CleanPatientRecord, report: Optional[ValidationReport] = None
) -> Bundle:
    """Build a FHIR ``collection`` Bundle for one patient.

    Any per-resource validation errors are appended to ``report`` (if given).
    """
    entries: List[BundleEntry] = []

    def _safe(resource_type: str, builder):
        try:
            resource = builder()
            entries.append(_entry(resource))
            return resource
        except ValidationError as exc:  # pragma: no cover - defensive
            if report is not None:
                report.add(record.patient_id, resource_type, str(exc))
            return None

    _safe("Patient", lambda: build_patient_resource(record))
    encounter = _safe("Encounter", lambda: build_encounter_resource(record))
    encounter_ref = Reference(reference=f"Encounter/enc-{record.patient_id}")

    for document in record.documents:
        _safe("DocumentReference", lambda d=document: build_document_reference(record, d, encounter_ref))

    observations: List[Observation] = []
    for lab in record.labs:
        obs = _safe("Observation", lambda l=lab: build_lab_observation(record, l))
        if obs is not None:
            observations.append(obs)
    if record.labs:
        _safe(
            "DiagnosticReport",
            lambda: build_diagnostic_report(record, observations, encounter_ref),
        )

    bundle = Bundle(
        id=f"bundle-{record.patient_id}",
        type="collection",
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
        entry=entries,
    )
    return bundle


def validate_bundle(bundle: Bundle, patient_id: str, report: ValidationReport) -> bool:
    """Round-trip a Bundle through the R4B parser to confirm validity."""
    try:
        Bundle.model_validate(bundle.model_dump())
        report.bundles_ok += 1
        return True
    except ValidationError as exc:
        report.bundles_failed += 1
        report.add(patient_id, "Bundle", str(exc))
        return False


def build_all_bundles(records: List[CleanPatientRecord]):
    """Build and validate bundles for every record.

    Returns ``(list_of_(patient_id, bundle), ValidationReport)``.
    """
    report = ValidationReport()
    bundles = []
    for record in records:
        bundle = build_patient_bundle(record, report)
        validate_bundle(bundle, record.patient_id, report)
        bundles.append((record.patient_id, bundle))
    return bundles, report
