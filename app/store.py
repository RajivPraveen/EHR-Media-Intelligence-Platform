"""SQLite + file-based persistence for FHIR bundles, patients and summaries.

This is the downstream store the assessment asks for (Task 2): validated
bundles are written both to SQLite (for querying) and to individual JSON files
under ``storage/bundles`` (for inspection / portability).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .config import settings
from .models import CleanPatientRecord


class Store:
    def __init__(self, db_path: Optional[Path] = None, bundle_dir: Optional[Path] = None):
        self.db_path = Path(db_path or settings.db_path)
        self.bundle_dir = Path(bundle_dir or settings.bundle_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        # FastAPI serves sync endpoints from a thread pool; allow cross-thread reads.
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                patient_id  TEXT PRIMARY KEY,
                mrn         TEXT,
                full_name   TEXT,
                dob         TEXT,
                gender      TEXT,
                sources     TEXT,
                has_warnings INTEGER,
                audit_json  TEXT
            );
            CREATE TABLE IF NOT EXISTS bundles (
                patient_id  TEXT PRIMARY KEY,
                bundle_json TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
            );
            CREATE TABLE IF NOT EXISTS records (
                record_id     TEXT PRIMARY KEY,
                patient_id    TEXT,
                resource_type TEXT,
                doc_type      TEXT,
                date          TEXT,
                title         TEXT,
                text          TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
            );
            CREATE TABLE IF NOT EXISTS summaries (
                patient_id  TEXT PRIMARY KEY,
                summary_json TEXT NOT NULL,
                model        TEXT,
                source_hash  TEXT,
                created_at   TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
            );
            """
        )
        self.conn.commit()

    # ---------------------------------------------------------------- patients
    def upsert_patient(self, record: CleanPatientRecord) -> None:
        demo = record.demographics
        self.conn.execute(
            """
            INSERT INTO patients (patient_id, mrn, full_name, dob, gender, sources,
                                  has_warnings, audit_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(patient_id) DO UPDATE SET
                mrn=excluded.mrn, full_name=excluded.full_name, dob=excluded.dob,
                gender=excluded.gender, sources=excluded.sources,
                has_warnings=excluded.has_warnings, audit_json=excluded.audit_json
            """,
            (
                record.patient_id,
                demo.mrn,
                demo.full_name,
                demo.dob.isoformat() if demo.dob else None,
                demo.gender.value,
                json.dumps(record.sources),
                int(record.has_warnings),
                record.audit_log.model_dump_json(),
            ),
        )
        self.conn.commit()

    def get_patient(self, patient_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
        ).fetchone()
        return dict(row) if row else None

    def all_patients(self) -> List[Dict]:
        rows = self.conn.execute("SELECT * FROM patients ORDER BY patient_id").fetchall()
        return [dict(r) for r in rows]

    # ----------------------------------------------------------------- bundles
    def save_bundle(self, patient_id: str, bundle) -> Path:
        bundle_json = bundle.model_dump_json()
        self.conn.execute(
            """
            INSERT INTO bundles (patient_id, bundle_json) VALUES (?, ?)
            ON CONFLICT(patient_id) DO UPDATE SET bundle_json=excluded.bundle_json
            """,
            (patient_id, bundle_json),
        )
        self.conn.commit()
        path = self.bundle_dir / f"{patient_id}.json"
        path.write_text(json.dumps(json.loads(bundle_json), indent=2), encoding="utf-8")
        return path

    def get_bundle(self, patient_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT bundle_json FROM bundles WHERE patient_id = ?", (patient_id,)
        ).fetchone()
        return json.loads(row["bundle_json"]) if row else None

    # ----------------------------------------------------------------- records
    def replace_records(self, patient_id: str, records: Iterable[Tuple]) -> None:
        """records: iterable of (record_id, resource_type, doc_type, date, title, text)."""
        self.conn.execute("DELETE FROM records WHERE patient_id = ?", (patient_id,))
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO records
                (record_id, patient_id, resource_type, doc_type, date, title, text)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [(r[0], patient_id, r[1], r[2], r[3], r[4], r[5]) for r in records],
        )
        self.conn.commit()

    # --------------------------------------------------------------- summaries
    def save_summary(self, patient_id: str, summary: Dict, model: str, source_hash: str) -> None:
        from datetime import datetime, timezone

        self.conn.execute(
            """
            INSERT INTO summaries (patient_id, summary_json, model, source_hash, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(patient_id) DO UPDATE SET
                summary_json=excluded.summary_json, model=excluded.model,
                source_hash=excluded.source_hash, created_at=excluded.created_at
            """,
            (
                patient_id,
                json.dumps(summary),
                model,
                source_hash,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.conn.commit()

    def get_summary(self, patient_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT * FROM summaries WHERE patient_id = ?", (patient_id,)
        ).fetchone()
        if not row:
            return None
        out = dict(row)
        out["summary"] = json.loads(out.pop("summary_json"))
        return out

    def close(self) -> None:
        self.conn.close()
