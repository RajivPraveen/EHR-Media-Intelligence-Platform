"""Task 3 - AI-powered clinical summarization.

Generates a concise, structured clinical summary for each patient from their
cleaned record / FHIR bundle. Uses the Claude API (or OpenAI) when a key is
configured, and otherwise falls back to a deterministic, rule-based summarizer
so the pipeline is fully runnable offline.

Every summary includes:
  * chief_concern
  * key_diagnoses
  * recent_media  (imaging / labs)
  * flagged_anomalies
  * a <200-word narrative
  * a confidence score and an AI-generated disclaimer

Summaries are cached in SQLite keyed by ``patient_id + record fingerprint`` so
re-runs never re-hit the API for unchanged records.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

from .config import settings
from .models import CleanPatientRecord, DocumentType

DISCLAIMER = (
    "AI-generated summary for clinical decision support only. Not a substitute "
    "for professional medical judgment; verify against the source record."
)

_MEDIA_TYPES = {
    DocumentType.imaging_note,
    DocumentType.radiology,
    DocumentType.pathology,
    DocumentType.lab_report,
}

_ANOMALY_KEYWORDS = [
    "suspicious",
    "malignancy",
    "malignant",
    "carcinoma",
    "adenocarcinoma",
    "melanoma",
    "tumor",
    "mass",
    "nodule",
    "acute",
    "critical",
    "severe",
    "elevated",
    "abnormal",
    "stenosis",
    "tear",
    "anemia",
    "lesion",
]

_DIAGNOSIS_TERMS = [
    "NSTEMI", "STEMI", "myocardial infarction", "acute coronary syndrome",
    "adenocarcinoma", "carcinoma", "melanoma", "meningioma",
    "type 2 diabetes", "diabetes", "chronic kidney disease", "CKD",
    "hypothyroidism", "cholecystitis", "cholelithiasis", "osteoarthritis",
    "ACL", "meniscus tear", "anemia", "iron deficiency", "hyperlipidemia",
    "acute ischemic stroke", "stroke", "pulmonary embolism", "PE",
    "asthma", "COPD", "septic shock", "sepsis", "HIV",
    "major depressive disorder", "depression", "appendicitis",
    "acute cholecystitis", "tubular adenoma", "vasovagal syncope",
    "fracture", "pneumonia",
]


# --------------------------------------------------------------------------- #
# Fingerprint + cache
# --------------------------------------------------------------------------- #
def record_fingerprint(record: CleanPatientRecord) -> str:
    demo = record.demographics
    parts = [demo.mrn, demo.full_name, str(demo.dob), demo.gender.value]
    for d in sorted(record.documents, key=lambda x: x.document_id):
        parts.append(f"{d.type.value}|{d.date}|{d.text}")
    for lab in record.labs:
        parts.append(f"{lab.name}|{lab.value}|{lab.flag}|{lab.date}")
    blob = "||".join(parts)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class SummaryCache:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or settings.cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS summary_cache "
            "(key TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
        )
        self.conn.commit()

    @staticmethod
    def _key(patient_id: str, fingerprint: str) -> str:
        return hashlib.sha256(f"{patient_id}:{fingerprint}".encode()).hexdigest()

    def get(self, patient_id: str, fingerprint: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT value_json FROM summary_cache WHERE key = ?",
            (self._key(patient_id, fingerprint),),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, patient_id: str, fingerprint: str, value: Dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO summary_cache (key, value_json) VALUES (?, ?)",
            (self._key(patient_id, fingerprint), json.dumps(value)),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------- #
# Helpers shared by LLM + template paths
# --------------------------------------------------------------------------- #
def _trim_to_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).rstrip(",.;: ") + "..."


def _confidence(record: CleanPatientRecord) -> str:
    if record.has_warnings or record.demographics.dob is None:
        return "low"
    if record.documents and record.labs:
        return "high"
    if record.documents:
        return "moderate"
    return "low"


def build_clinical_context(record: CleanPatientRecord) -> str:
    """Render the record into a compact text context for the LLM prompt."""
    demo = record.demographics
    lines = [
        f"Patient: {demo.full_name} (MRN {demo.mrn})",
        f"DOB: {demo.dob or 'unknown'} | Gender: {demo.gender.value}",
        "",
        "Documents:",
    ]
    for d in sorted(record.documents, key=lambda x: (x.date or __import__('datetime').date.min)):
        lines.append(f"- [{d.type.value} {d.date or 'undated'}] {d.title}: {d.text}")
    if record.labs:
        lines.append("")
        lines.append("Labs:")
        for lab in record.labs:
            val = f"{lab.value} {lab.unit or ''}".strip()
            flag = f" [{lab.flag}]" if lab.flag else ""
            ref = f" (ref {lab.reference_range})" if lab.reference_range else ""
            lines.append(f"- {lab.name}: {val}{flag}{ref} on {lab.date or 'undated'}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Deterministic (offline) summarizer
# --------------------------------------------------------------------------- #
def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def template_summary(record: CleanPatientRecord) -> Dict:
    docs = sorted(record.documents, key=lambda x: (x.date is None, x.date), reverse=True)
    all_text = " ".join(d.text for d in record.documents)

    # Chief concern: explicit "Chief concern:" phrase, else first sentence of latest doc.
    chief = None
    m = re.search(r"chief concern[:\-]?\s*([^.]+)", all_text, re.IGNORECASE)
    if m:
        chief = m.group(1).strip().rstrip(".")
    elif docs:
        sents = _split_sentences(docs[0].text)
        chief = sents[0] if sents else docs[0].title
    else:
        chief = "No documented chief concern."

    # Key diagnoses: term scan (dedup, preserve order).
    diagnoses: List[str] = []
    lower = all_text.lower()
    for term in _DIAGNOSIS_TERMS:
        if term.lower() in lower and term not in diagnoses:
            diagnoses.append(term)
    if not diagnoses:
        diagnoses = ["See source documents; no coded diagnosis extracted."]

    # Recent media: imaging/labs documents + discrete labs.
    media: List[str] = []
    for d in docs:
        if d.type in _MEDIA_TYPES:
            media.append(f"{d.title} ({d.type.value}, {d.date or 'undated'})")
    for lab in record.labs:
        flag = f" {lab.flag}" if lab.flag else ""
        media.append(f"{lab.name} {lab.value or ''}{flag}".strip())
    if not media:
        media = ["No imaging or lab media on file."]

    # Flagged anomalies: abnormal labs + anomaly keywords in text.
    anomalies: List[str] = []
    for lab in record.labs:
        if lab.flag and lab.flag.upper() in {"H", "L", "A", "HH", "LL", "CRIT"}:
            anomalies.append(f"{lab.name} {lab.value or ''} ({lab.flag})".strip())
    for sent in _split_sentences(all_text):
        if any(k in sent.lower() for k in _ANOMALY_KEYWORDS):
            anomalies.append(sent.rstrip("."))
    anomalies = list(dict.fromkeys(anomalies))[:5]
    if not anomalies:
        anomalies = ["None explicitly flagged."]

    narrative = (
        f"{record.demographics.full_name} presents with {chief.lower()}. "
        f"Documented conditions include {', '.join(diagnoses[:4])}. "
        f"Relevant media: {'; '.join(media[:3])}. "
        f"Flagged findings: {'; '.join(anomalies[:3])}."
    )
    narrative = _trim_to_words(narrative, settings.summary_max_words)

    return {
        "chief_concern": chief,
        "key_diagnoses": diagnoses[:6],
        "recent_media": media[:6],
        "flagged_anomalies": anomalies,
        "narrative": narrative,
        "word_count": len(narrative.split()),
        "confidence": _confidence(record),
        "disclaimer": DISCLAIMER,
        "generated_by": "template",
        "model": "rule-based-v1",
        "cached": False,
    }


# --------------------------------------------------------------------------- #
# LLM summarizers
# --------------------------------------------------------------------------- #
_SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. Given a patient's cleaned EHR "
    "record, produce a concise, clinically accurate summary. Respond with ONLY "
    "valid JSON matching this schema: "
    '{"chief_concern": str, "key_diagnoses": [str], "recent_media": [str], '
    '"flagged_anomalies": [str], "narrative": str}. '
    "The narrative MUST be under 200 words, factual, and grounded strictly in the "
    "provided record. Do not invent findings. Do not include PHI beyond what is given."
)


def _postprocess_llm(data: Dict, record: CleanPatientRecord, generated_by: str, model: str) -> Dict:
    narrative = _trim_to_words(str(data.get("narrative", "")), settings.summary_max_words)
    return {
        "chief_concern": str(data.get("chief_concern", "")).strip() or "Not specified.",
        "key_diagnoses": [str(x) for x in data.get("key_diagnoses", [])][:6],
        "recent_media": [str(x) for x in data.get("recent_media", [])][:6],
        "flagged_anomalies": [str(x) for x in data.get("flagged_anomalies", [])][:6],
        "narrative": narrative,
        "word_count": len(narrative.split()),
        "confidence": _confidence(record),
        "disclaimer": DISCLAIMER,
        "generated_by": generated_by,
        "model": model,
        "cached": False,
    }


def _extract_json(text: str) -> Dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object found in LLM response")
    return json.loads(m.group(0))


def anthropic_summary(record: CleanPatientRecord) -> Dict:
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    context = build_clinical_context(record)
    msg = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=700,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Patient record:\n\n{context}"}],
    )
    text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
    return _postprocess_llm(_extract_json(text), record, "anthropic", settings.anthropic_model)


def openai_summary(record: CleanPatientRecord) -> Dict:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    context = build_clinical_context(record)
    resp = client.chat.completions.create(
        model=settings.openai_model,
        max_tokens=700,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Patient record:\n\n{context}"},
        ],
    )
    text = resp.choices[0].message.content or ""
    return _postprocess_llm(_extract_json(text), record, "openai", settings.openai_model)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
class Summarizer:
    def __init__(self, cache: Optional[SummaryCache] = None):
        self.cache = cache or SummaryCache()
        self.provider = settings.llm_provider

    def summarize(self, record: CleanPatientRecord, use_cache: bool = True) -> Dict:
        fingerprint = record_fingerprint(record)
        if use_cache:
            cached = self.cache.get(record.patient_id, fingerprint)
            if cached is not None:
                cached = dict(cached)
                cached["cached"] = True
                return cached

        summary = self._generate(record)
        summary["fingerprint"] = fingerprint
        self.cache.set(record.patient_id, fingerprint, summary)
        return summary

    def _generate(self, record: CleanPatientRecord) -> Dict:
        try:
            if self.provider == "anthropic":
                return anthropic_summary(record)
            if self.provider == "openai":
                return openai_summary(record)
        except Exception as exc:  # network / parse / auth failure -> graceful fallback
            fallback = template_summary(record)
            fallback["generated_by"] = "template (LLM fallback)"
            fallback["llm_error"] = str(exc)[:200]
            return fallback
        return template_summary(record)

    def close(self) -> None:
        self.cache.close()
