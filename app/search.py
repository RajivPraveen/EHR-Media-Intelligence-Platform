"""Task 4 - Semantic search.

Embeds FHIR document text and AI summaries and indexes them in a vector store
for natural-language retrieval.

Design:
  * Embeddings   -> sentence-transformers ``all-MiniLM-L6-v2`` when available,
                    otherwise a deterministic hashing bag-of-words vectorizer
                    (so search works with zero network access).
  * Vector store -> ChromaDB when available, otherwise an in-memory NumPy
                    cosine-similarity store.

Both backends support filtering by FHIR resource type and by date range, and
return the top-K patient-record matches with relevance scores.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence

import numpy as np

from .config import settings


@dataclass
class SearchUnit:
    """One indexable unit of text tied to a patient and FHIR resource type."""

    unit_id: str
    patient_id: str
    patient_name: str
    mrn: str
    resource_type: str          # Patient | DocumentReference | DiagnosticReport | Summary
    doc_type: str               # finer category e.g. imaging_note, lab_report
    date: Optional[str]         # ISO date string or None
    title: str
    text: str


@dataclass
class SearchResult:
    unit_id: str
    patient_id: str
    patient_name: str
    mrn: str
    resource_type: str
    doc_type: str
    date: Optional[str]
    title: str
    snippet: str
    score: float


# --------------------------------------------------------------------------- #
# Embedders
# --------------------------------------------------------------------------- #
class HashingEmbedder:
    """Deterministic, dependency-free fallback embedder (hashed bag-of-words)."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-bow-{dim}"

    @staticmethod
    def _token_index(tok: str, dim: int) -> int:
        # Deterministic across processes (unlike the built-in hash(), which is
        # salted per interpreter via PYTHONHASHSEED and would make search results
        # non-reproducible from run to run).
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            idx = self._token_index(tok, self.dim)
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._embed_one(t) for t in texts])


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float32
        )


def build_embedder(prefer_transformer: bool = True):
    """Return the best available embedder, falling back to hashing."""
    if prefer_transformer:
        try:
            return SentenceTransformerEmbedder(settings.embedding_model)
        except Exception:
            pass
    return HashingEmbedder()


# --------------------------------------------------------------------------- #
# Vector stores
# --------------------------------------------------------------------------- #
def _is_stale_collection_error(exc: Exception) -> bool:
    """Heuristic: does this exception mean our collection handle is stale?

    Matches Chroma's ``NotFoundError`` (by class name to avoid a hard import)
    and the "does not exist" message it raises when the underlying collection
    was deleted/recreated by another process.
    """
    name = type(exc).__name__
    msg = str(exc).lower()
    return name in {"NotFoundError", "InvalidCollectionException"} or (
        "collection" in msg and ("does not exist" in msg or "not found" in msg)
    )


def _date_ord(date: Optional[str]) -> int:
    if not date:
        return 0
    try:
        return dt.date.fromisoformat(date).toordinal()
    except ValueError:
        return 0


class NumpyVectorStore:
    """Simple, exact cosine-similarity store. Ideal for <= a few thousand units."""

    def __init__(self):
        self.matrix: Optional[np.ndarray] = None
        self.units: List[SearchUnit] = []

    def reset(self) -> None:
        self.matrix = None
        self.units = []

    def add(self, units: List[SearchUnit], embeddings: np.ndarray) -> None:
        self.units.extend(units)
        self.matrix = embeddings if self.matrix is None else np.vstack([self.matrix, embeddings])

    def query(
        self,
        embedding: np.ndarray,
        top_k: int,
        resource_types: Optional[Sequence[str]],
        date_from: Optional[str],
        date_to: Optional[str],
    ) -> List[SearchResult]:
        if self.matrix is None or not self.units:
            return []
        # Some BLAS backends emit spurious divide/overflow warnings during the
        # matmul; we sanitize the output with nan_to_num anyway, so silence them.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sims = np.nan_to_num(self.matrix @ embedding, nan=0.0, posinf=0.0, neginf=0.0)
        from_ord = _date_ord(date_from) if date_from else None
        to_ord = _date_ord(date_to) if date_to else None

        scored = []
        for i, unit in enumerate(self.units):
            if resource_types and unit.resource_type not in resource_types:
                continue
            if from_ord or to_ord:
                uord = _date_ord(unit.date)
                if from_ord and uord and uord < from_ord:
                    continue
                if to_ord and uord and uord > to_ord:
                    continue
                if (from_ord or to_ord) and not uord:
                    continue
            scored.append((float(sims[i]), unit))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [_to_result(u, s) for s, u in scored[:top_k]]


class ChromaVectorStore:
    def __init__(self, collection_name: str = "ehr_records"):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection_name = collection_name
        self._get_or_create()

    def _get_or_create(self):
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )
        return self.collection

    def _with_fresh_collection(self, op):
        """Run a collection operation, refreshing the handle if it went stale.

        The persistent Chroma store is shared on disk, so another process (a
        second server, a ``run_pipeline`` invocation, or an auto-reload) can
        delete and recreate the collection while this instance still holds a
        handle to the old one. That surfaces as a ``NotFoundError`` on the next
        call. We recover by re-fetching the collection by name and retrying once.
        """
        try:
            return op(self.collection)
        except Exception as exc:  # noqa: BLE001 - recover from stale-handle errors
            if not _is_stale_collection_error(exc):
                raise
            return op(self._get_or_create())

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._get_or_create()

    def add(self, units: List[SearchUnit], embeddings: np.ndarray) -> None:
        payload = dict(
            ids=[u.unit_id for u in units],
            embeddings=[e.tolist() for e in embeddings],
            documents=[u.text for u in units],
            metadatas=[
                {
                    "patient_id": u.patient_id,
                    "patient_name": u.patient_name,
                    "mrn": u.mrn,
                    "resource_type": u.resource_type,
                    "doc_type": u.doc_type,
                    "date": u.date or "",
                    "date_ord": _date_ord(u.date),
                    "title": u.title,
                }
                for u in units
            ],
        )
        self._with_fresh_collection(lambda col: col.add(**payload))

    def query(
        self,
        embedding: np.ndarray,
        top_k: int,
        resource_types: Optional[Sequence[str]],
        date_from: Optional[str],
        date_to: Optional[str],
    ) -> List[SearchResult]:
        clauses = []
        if resource_types:
            clauses.append({"resource_type": {"$in": list(resource_types)}})
        if date_from:
            clauses.append({"date_ord": {"$gte": _date_ord(date_from)}})
        if date_to:
            clauses.append({"date_ord": {"$lte": _date_ord(date_to)}})
        where = None
        if len(clauses) == 1:
            where = clauses[0]
        elif clauses:
            where = {"$and": clauses}

        res = self._with_fresh_collection(
            lambda col: col.query(
                query_embeddings=[embedding.tolist()],
                n_results=top_k,
                where=where,
                include=["metadatas", "documents", "distances"],
            )
        )
        results: List[SearchResult] = []
        ids = res.get("ids", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        docs = res.get("documents", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for uid, meta, doc, dist in zip(ids, metas, docs, dists):
            score = 1.0 - float(dist)
            results.append(
                SearchResult(
                    unit_id=uid,
                    patient_id=meta.get("patient_id", ""),
                    patient_name=meta.get("patient_name", ""),
                    mrn=meta.get("mrn", ""),
                    resource_type=meta.get("resource_type", ""),
                    doc_type=meta.get("doc_type", ""),
                    date=meta.get("date") or None,
                    title=meta.get("title", ""),
                    snippet=_snippet(doc),
                    score=round(score, 4),
                )
            )
        return results


def _snippet(text: str, length: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length].rsplit(" ", 1)[0] + "..."


def _to_result(unit: SearchUnit, score: float) -> SearchResult:
    return SearchResult(
        unit_id=unit.unit_id,
        patient_id=unit.patient_id,
        patient_name=unit.patient_name,
        mrn=unit.mrn,
        resource_type=unit.resource_type,
        doc_type=unit.doc_type,
        date=unit.date,
        title=unit.title,
        snippet=_snippet(unit.text),
        score=round(score, 4),
    )


# --------------------------------------------------------------------------- #
# Facade
# --------------------------------------------------------------------------- #
class SemanticSearch:
    def __init__(self, embedder=None, backend: str = "auto", prefer_transformer: bool = True):
        self.embedder = embedder or build_embedder(prefer_transformer)
        self.backend_name, self.store = self._make_store(backend)

    def _make_store(self, backend: str):
        if backend in ("auto", "chroma"):
            try:
                return "chroma", ChromaVectorStore()
            except Exception:
                if backend == "chroma":
                    raise
        return "numpy", NumpyVectorStore()

    def index(self, units: List[SearchUnit], reset: bool = True) -> int:
        if reset:
            self.store.reset()
        if not units:
            return 0
        embeddings = self.embedder.encode([f"{u.title}. {u.text}" for u in units])
        self.store.add(units, embeddings)
        return len(units)

    def search(
        self,
        query: str,
        top_k: int = 5,
        resource_types: Optional[Sequence[str]] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[SearchResult]:
        q_emb = self.embedder.encode([query])[0]
        return self.store.query(q_emb, top_k, resource_types, date_from, date_to)
