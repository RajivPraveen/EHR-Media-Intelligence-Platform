"""Canonical intermediate representation produced by the ingestion pipeline.

These Pydantic v2 models are the clean, validated hand-off point between raw
ingestion (Task 1) and FHIR mapping (Task 2). Every cleaning decision is
recorded in a per-record :class:`AuditLog`.
"""
from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Gender(str, Enum):
    """FHIR R4 administrative-gender value set."""

    male = "male"
    female = "female"
    other = "other"
    unknown = "unknown"


class DocumentType(str, Enum):
    """Canonical clinical media/document categories."""

    discharge_summary = "discharge_summary"
    progress_note = "progress_note"
    imaging_note = "imaging_note"
    radiology = "radiology"
    pathology = "pathology"
    lab_report = "lab_report"
    other = "other"


class AuditAction(str, Enum):
    normalized = "normalized"
    imputed = "imputed"
    defaulted = "defaulted"
    dropped = "dropped"
    merged = "merged"
    conflict = "conflict"
    flagged = "flagged"


class AuditEntry(BaseModel):
    """A single traceable change made while cleaning a record."""

    field: str
    action: AuditAction
    old: Optional[str] = None
    new: Optional[str] = None
    reason: str
    source: Optional[str] = None
    timestamp: dt.datetime = Field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))


class AuditLog(BaseModel):
    entries: List[AuditEntry] = Field(default_factory=list)

    def add(
        self,
        field: str,
        action: AuditAction,
        reason: str,
        old: object = None,
        new: object = None,
        source: Optional[str] = None,
    ) -> None:
        self.entries.append(
            AuditEntry(
                field=field,
                action=action,
                reason=reason,
                old=None if old is None else str(old),
                new=None if new is None else str(new),
                source=source,
            )
        )

    def __len__(self) -> int:  # convenience for tests
        return len(self.entries)


class Demographics(BaseModel):
    """Canonicalized patient demographics."""

    mrn: str
    full_name: str
    family_name: Optional[str] = None
    given_names: List[str] = Field(default_factory=list)
    dob: Optional[dt.date] = None
    gender: Gender = Gender.unknown
    phone: Optional[str] = None

    @field_validator("mrn")
    @classmethod
    def _mrn_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("mrn must not be empty")
        return v


class CleanDocument(BaseModel):
    """A cleaned unstructured document / media record."""

    document_id: str
    type: DocumentType = DocumentType.other
    date: Optional[dt.date] = None
    title: str
    text: str
    source: str


class CleanLab(BaseModel):
    """A cleaned discrete lab observation."""

    name: str
    value: Optional[str] = None
    unit: Optional[str] = None
    date: Optional[dt.date] = None
    flag: Optional[str] = None
    reference_range: Optional[str] = None


class CleanPatientRecord(BaseModel):
    """The clean, validated per-patient intermediate representation."""

    patient_id: str
    demographics: Demographics
    documents: List[CleanDocument] = Field(default_factory=list)
    labs: List[CleanLab] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    audit_log: AuditLog = Field(default_factory=AuditLog)

    @property
    def has_warnings(self) -> bool:
        return any(
            e.action in (AuditAction.conflict, AuditAction.flagged)
            for e in self.audit_log.entries
        )
