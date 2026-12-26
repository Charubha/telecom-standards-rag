"""End-to-end RAG pipeline wiring ingestion, incremental manifest, hybrid retrieval, and QA."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from app.config import Settings, settings as default_settings
from app.embeddings import build_embedder
from app.generator import generate_answer
from app.ingestion import IndexManifest, doc_version_key, load_corpus
from app.retrieval import HybridRetriever, build_reranker
from app.schemas import IngestResponse, QueryRequest, QueryResponse


class RAGPipeline:
    def __init__(self, config: Optional[Settings] = None) -> None:
        self.config = config or default_settings
        self.embedder = build_embedder(
            use_offline=self.config.use_offline_embedder,
            model_name=self.config.embedding_model,
            offline_dim=self.config.offline_embedding_dim,
            backend=self.config.embedding_backend,
            cloudflare_account_id=self.config.cloudflare_account_id,
            cloudflare_api_token=self.config.cloudflare_api_token,
            cloudflare_model=self.config.cloudflare_embedding_model,
            cloudflare_dim=self.config.cloudflare_embedding_dim,
            timeout_seconds=self.config.llm_timeout_seconds,
        )
        resolved_embed_backend = (
            "offline"
            if self.config.use_offline_embedder
            else self.config.embedding_backend.lower()
        )
        vector_backend = self.config.vector_backend.lower().strip() or "qdrant"
        if vector_backend == "weaviate":
            from app.vector_store import normalize_weaviate_url

            target_uri = normalize_weaviate_url(self.config.weaviate_url)
            target_collection = self.config.weaviate_collection.strip() or "TelecomStandards"
            self.index_target: dict[str, object] = {
                "vector_backend": "weaviate",
                "weaviate_url": target_uri,
                "collection": target_collection,
                "embedding_backend": resolved_embed_backend,
                "embedding_model": self.embedder.model_name,
                "embedding_dim": self.embedder.dimension,
            }
        else:
            qdrant_url = self.config.qdrant_url.strip().rstrip("/")
            self.index_target = {
                "qdrant_target": qdrant_url if qdrant_url else str(self.config.qdrant_path.resolve()),
                "collection": self.config.qdrant_collection,
                "embedding_backend": resolved_embed_backend,
                "embedding_model": self.embedder.model_name,
                "embedding_dim": self.embedder.dimension,
            }
        self.manifest = IndexManifest(
            self.config.index_manifest_path,
            expected_target=self.index_target,
        )
        self.reranker = build_reranker(
            use_offline=self.config.use_offline_embedder,
            model_name=self.config.reranker_model,
        )
        self.retriever = HybridRetriever(
            qdrant_path=self.config.qdrant_path,
            collection_name=self.config.qdrant_collection,
            embedder=self.embedder,
            reranker=self.reranker,
            rrf_k=self.config.rrf_k,
            qdrant_url=self.config.qdrant_url,
            qdrant_api_key=self.config.qdrant_api_key,
            vector_backend=vector_backend,
            weaviate_url=self.config.weaviate_url,
            weaviate_api_key=self.config.weaviate_api_key,
            weaviate_collection=self.config.weaviate_collection,
        )

    def ingest(
        self,
        corpus_dir: Optional[Path] = None,
        force_reindex: bool = False,
    ) -> IngestResponse:
        target_dir = corpus_dir or self.config.corpus_dir
        docs = load_corpus(
            target_dir,
            max_chunk_chars=self.config.max_chunk_chars,
            chunk_overlap_chars=self.config.chunk_overlap_chars,
            pdf_parser=self.config.pdf_parser,
        )

        added: list[str] = []
        updated: list[str] = []
        removed: list[str] = []
        skipped: list[str] = []
        chunks_indexed = 0
        changed = False
        store_was_empty = self.retriever.count_chunks() == 0

        for meta, chunks in docs:
            status = (
                "added"
                if store_was_empty
                else self.manifest.classify(meta, force=force_reindex)
            )
            label = f"{meta.doc_id} v{meta.version}"
            if status == "unchanged":
                skipped.append(label)
                continue

            if status == "updated":
                stale_ids = self.manifest.old_chunk_ids(meta)
                self.retriever.delete_chunk_ids(stale_ids)
                updated.append(label)
            else:
                added.append(label)

            self.retriever.upsert_chunks(chunks)
            self.manifest.record(meta, [c.chunk_id for c in chunks])
            self.manifest.save()
            chunks_indexed += len(chunks)
            changed = True

        # Only prune stale documents on a full corpus load that found at least one valid doc.
        is_full_corpus = target_dir.resolve() == self.config.corpus_dir.resolve()
        if is_full_corpus and docs:
            active_keys = {doc_version_key(meta) for meta, _ in docs}
            stale_keys = sorted(key for key in self.manifest.entries if key not in active_keys)
            for key in stale_keys:
                entry = self.manifest.remove(key)
                if entry is None:
                    continue
                self.retriever.delete_chunk_ids(list(entry.get("chunk_ids", [])))
                self.manifest.save()
                removed.append(f"{entry['doc_id']} v{entry['version']}")
                changed = True

        if changed:
            self.retriever.rebuild_bm25_index()

        return IngestResponse(
            added=added,
            updated=updated,
            removed=removed,
            skipped_unchanged=skipped,
            total_chunks_indexed=chunks_indexed,
            total_chunks_in_store=self.retriever.count_chunks(),
        )

    def list_documents(self) -> list[dict]:
        docs = []
        for entry in self.manifest.entries.values():
            docs.append(
                {
                    "doc_id": entry["doc_id"],
                    "title": entry["title"],
                    "source": entry["source"],
                    "version": entry["version"],
                    "release": entry["release"],
                    "chunk_count": len(entry.get("chunk_ids", [])),
                }
            )
        docs.sort(key=lambda d: (d["doc_id"], d["version"]))
        return docs

    def query(self, request: QueryRequest) -> QueryResponse:
        start = time.perf_counter()
        top_k = request.top_k if request.top_k is not None else self.config.top_k_final
        retrieved = self.retriever.search(
            query=request.question,
            top_k_dense=self.config.top_k_dense,
            top_k_bm25=self.config.top_k_bm25,
            top_k_fused=self.config.top_k_fused,
            top_k_final=top_k,
            doc_id=request.doc_id,
            version=request.version,
            release=request.release,
        )
        answer, abstained, citations, backend_used = generate_answer(
            question=request.question,
            retrieved=retrieved,
            min_rerank_score=self.config.min_rerank_score,
            llm_backend=self.config.llm_backend,
            gemini_api_key=self.config.gemini_api_key,
            gemini_model=self.config.gemini_model,
            cloudflare_account_id=self.config.cloudflare_account_id,
            cloudflare_api_token=self.config.cloudflare_api_token,
            cloudflare_model=self.config.cloudflare_model,
            timeout_seconds=self.config.llm_timeout_seconds,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        debug = [
            {
                "label": item.chunk.citation_label,
                "dense_rank": item.dense_rank,
                "bm25_rank": item.bm25_rank,
                "rrf_score": round(item.rrf_score, 5),
                "rerank_score": round(item.rerank_score, 4),
            }
            for item in retrieved
        ]
        return QueryResponse(
            question=request.question,
            answer=answer,
            abstained=abstained,
            citations=citations,
            backend_used=backend_used,
            latency_ms=latency_ms,
            retrieval_debug=debug,
        )

    def close(self) -> None:
        self.retriever.close()
