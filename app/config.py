"""Central configuration.

Settings are read from environment variables (optionally loaded from a local
`.env` file). Everything has a sensible default so the whole pipeline runs
offline with zero configuration.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Load .env if python-dotenv is available (optional convenience).
try:  # pragma: no cover - trivial
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STORAGE_DIR = PROJECT_ROOT / "storage"


@dataclass
class Settings:
    """Runtime settings for the platform."""

    # Storage
    storage_dir: Path = STORAGE_DIR
    db_path: Path = STORAGE_DIR / "ehr.db"
    bundle_dir: Path = STORAGE_DIR / "bundles"
    cache_path: Path = STORAGE_DIR / "summary_cache.db"
    chroma_dir: Path = STORAGE_DIR / "chroma"

    # LLM summarization
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "").strip()
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    summary_max_words: int = int(os.getenv("SUMMARY_MAX_WORDS", "200"))

    # Embeddings / search
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    def ensure_dirs(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.bundle_dir.mkdir(parents=True, exist_ok=True)

    @property
    def llm_provider(self) -> str:
        """Which real LLM provider is configured, if any."""
        if self.anthropic_api_key:
            return "anthropic"
        if self.openai_api_key:
            return "openai"
        return "none"


settings = Settings()


def default_input_paths() -> list[Path]:
    """Discover all ingestible sample files under ``data/``."""
    paths: list[Path] = []
    for pattern in ("*.json", "*.csv", "*.txt"):
        paths.extend(sorted(DATA_DIR.glob(pattern)))
    return paths
