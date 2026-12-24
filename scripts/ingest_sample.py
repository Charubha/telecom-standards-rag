"""CLI helper to incrementally index data/corpus into local Qdrant storage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Index telecom standards corpus.")
    parser.add_argument("--offline", action="store_true", help="Use offline hash embedder.")
    parser.add_argument("--force", action="store_true", help="Force re-index of all documents.")
    parser.add_argument("--corpus-dir", default="data/corpus", help="Path to corpus folder.")
    args = parser.parse_args()

    cfg = Settings(
        corpus_dir=Path(args.corpus_dir),
        use_offline_embedder=args.offline,
    )
    pipeline = RAGPipeline(config=cfg)
    try:
        result = pipeline.ingest(force_reindex=args.force)
        print("Ingestion summary:")
        print(f"  Added:             {result.added}")
        print(f"  Updated:           {result.updated}")
        print(f"  Skipped unchanged: {result.skipped_unchanged}")
        print(f"  Chunks indexed:    {result.total_chunks_indexed}")
        print(f"  Total in store:    {result.total_chunks_in_store}")
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
