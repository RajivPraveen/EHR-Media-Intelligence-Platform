#!/usr/bin/env python
"""Run the full EHR pipeline from the command line.

Examples
--------
    python scripts/run_pipeline.py                      # build everything
    python scripts/run_pipeline.py --search "lung nodule"
    python scripts/run_pipeline.py --no-transformer     # force offline embedder
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="EHR Media Intelligence pipeline")
    ap.add_argument("inputs", nargs="*", type=Path, help="Input files (default: data/*)")
    ap.add_argument("--search", help="Run a demo search query after building")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-transformer", action="store_true", help="Force hashing embedder")
    ap.add_argument("--backend", default="auto", choices=["auto", "chroma", "numpy"])
    args = ap.parse_args()

    result = run_pipeline(
        inputs=args.inputs or None,
        prefer_transformer=not args.no_transformer,
        search_backend=args.backend,
    )

    from app.config import default_input_paths

    inputs_used = args.inputs or default_input_paths()
    print("Input files:")
    for p in inputs_used:
        print(f"  - {p.name}")
    print()
    print(result.validation_report.render())
    print()
    print(f"Patients ingested : {len(result.records)}")
    print(f"Search units      : {result.search_units}")
    print(f"Embedder          : {getattr(result.search.embedder, 'name', '?')}")
    print(f"Vector store       : {result.search.backend_name}")
    warned = [r.patient_id for r in result.records if r.has_warnings]
    if warned:
        print(f"Records w/ warnings: {', '.join(warned)}")

    if args.search:
        print("\n" + "=" * 50)
        print(f"Search: {args.search!r}")
        print("=" * 50)
        for hit in result.search.search(args.search, top_k=args.top_k):
            print(f"[{hit.score:.3f}] {hit.patient_name} ({hit.mrn}) "
                  f"- {hit.resource_type}: {hit.title}")
            print(f"        {hit.snippet[:120]}")

    if result.store is not None:
        result.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
