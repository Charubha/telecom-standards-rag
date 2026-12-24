"""Evaluation harness measuring Recall@K, MRR, citation correctness, abstention, and P95 latency."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.pipeline import RAGPipeline
from app.schemas import QueryRequest


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def matches_expected_chunk(item_label: str, expected_doc_id: str | None, expected_version: str | None, expected_section: str | None) -> bool:
    if expected_doc_id and expected_doc_id not in item_label:
        return False
    if expected_version and f"v{expected_version}" not in item_label:
        return False
    if expected_section and expected_section.lower() not in item_label.lower():
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate telecom RAG retrieval and grounding.")
    parser.add_argument("--corpus-dir", default="data/summaries", help="Path to corpus folder.")
    parser.add_argument("--eval-file", default="data/eval_set.jsonl")
    parser.add_argument("--output", default="eval_results/latest.json")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--offline", action="store_true", help="Use offline embedder & lexical reranker.")
    parser.add_argument("--min-score", type=float, default=None, help="Override MIN_RERANK_SCORE threshold.")
    args = parser.parse_args()

    # Keep offline and neural evaluation indexes separate so dimensions/embeddings never clash.
    suffix = "offline" if args.offline else "neural"
    cfg_kwargs = {
        "corpus_dir": Path(args.corpus_dir),
        "qdrant_path": Path(f"storage/eval_{suffix}_qdrant"),
        "index_manifest_path": Path(f"storage/eval_{suffix}_manifest.json"),
        "use_offline_embedder": args.offline,
        "min_rerank_score": args.min_score if args.min_score is not None else (0.30 if args.offline else 0.15),
    }
    if args.offline:
        cfg_kwargs["llm_backend"] = "extractive"
    cfg = Settings(**cfg_kwargs)
    pipeline = RAGPipeline(config=cfg)

    try:
        ingest_info = pipeline.ingest()
        print(
            f"Corpus ready ({suffix} mode): "
            f"added={len(ingest_info.added)}, skipped={len(ingest_info.skipped_unchanged)}, "
            f"total_chunks={ingest_info.total_chunks_in_store}"
        )

        rows = [
            json.loads(line)
            for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        answerable_total = 0
        unanswerable_total = 0
        recall_hits = 0
        reciprocal_ranks: list[float] = []
        citation_correct = 0
        keyword_scores: list[float] = []
        abstention_correct = 0
        false_abstentions = 0
        latencies_ms: list[float] = []
        details: list[dict] = []

        for row in rows:
            req = QueryRequest(
                question=row["question"],
                top_k=args.top_k,
                doc_id=row.get("doc_id_filter"),
                version=row.get("version_filter"),
            )
            resp = pipeline.query(req)
            latencies_ms.append(resp.latency_ms)

            if not row["answerable"]:
                unanswerable_total += 1
                ok = resp.abstained
                if ok:
                    abstention_correct += 1
                details.append(
                    {
                        "id": row["id"],
                        "answerable": False,
                        "abstained": resp.abstained,
                        "top_rerank_score": resp.retrieval_debug[0]["rerank_score"] if resp.retrieval_debug else 0.0,
                        "latency_ms": resp.latency_ms,
                    }
                )
                continue

            answerable_total += 1
            if resp.abstained:
                false_abstentions += 1

            first_hit_rank = 0
            for rank, dbg in enumerate(resp.retrieval_debug, start=1):
                if matches_expected_chunk(
                    dbg["label"],
                    row.get("expected_doc_id"),
                    row.get("expected_version"),
                    row.get("expected_section_substr"),
                ):
                    first_hit_rank = rank
                    break

            hit = first_hit_rank > 0
            if hit:
                recall_hits += 1
                reciprocal_ranks.append(1.0 / first_hit_rank)
            else:
                reciprocal_ranks.append(0.0)

            cited_ok = False
            if not resp.abstained:
                for cit in resp.citations:
                    if matches_expected_chunk(
                        cit.label,
                        row.get("expected_doc_id"),
                        row.get("expected_version"),
                        row.get("expected_section_substr"),
                    ) and cit.label in resp.answer:
                        cited_ok = True
                        break
            if cited_ok:
                citation_correct += 1

            required = row.get("required_keywords") or []
            if required:
                ans_lower = resp.answer.lower()
                found = sum(1 for kw in required if kw.lower() in ans_lower)
                keyword_scores.append(found / len(required))

            details.append(
                {
                    "id": row["id"],
                    "answerable": True,
                    "recall_hit": hit,
                    "first_hit_rank": first_hit_rank,
                    "citation_correct": cited_ok,
                    "abstained": resp.abstained,
                    "top_rerank_score": resp.retrieval_debug[0]["rerank_score"] if resp.retrieval_debug else 0.0,
                    "latency_ms": resp.latency_ms,
                }
            )

        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": suffix,
            "embedding_model": pipeline.embedder.model_name,
            "reranker_model": pipeline.reranker.name,
            "min_rerank_score": cfg.min_rerank_score,
            "top_k": args.top_k,
            "num_answerable": answerable_total,
            "num_unanswerable": unanswerable_total,
            f"recall_at_{args.top_k}": round(recall_hits / max(answerable_total, 1), 4),
            "mrr": round(sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1), 4),
            "citation_correctness": round(citation_correct / max(answerable_total, 1), 4),
            "answer_keyword_coverage": round(sum(keyword_scores) / max(len(keyword_scores), 1), 4),
            "abstention_accuracy": round(abstention_correct / max(unanswerable_total, 1), 4),
            "false_abstention_rate": round(false_abstentions / max(answerable_total, 1), 4),
            "latency_p50_ms": percentile(latencies_ms, 50),
            "latency_p95_ms": percentile(latencies_ms, 95),
        }

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summary, "details": details}, indent=2),
            encoding="utf-8",
        )

        print("\nEvaluation Summary:")
        for key, value in summary.items():
            print(f"  {key:26s}: {value}")
        print(f"\nSaved full report to {out_path}")
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
