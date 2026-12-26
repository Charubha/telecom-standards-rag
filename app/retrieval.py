"""Hybrid retrieval: Qdrant dense search + BM25 sparse search + RRF + cross-encoder reranking."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Protocol

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from app.embeddings import Embedder
from app.schemas import Chunk, RetrievedChunk
from app.text_utils import TOKEN_RE, tokenize
from app.vector_store import WeaviateVectorStore


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class Reranker(Protocol):
    name: str

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        ...


class CrossEncoderReranker:
    """Scores (query, chunk) pairs jointly using a Hugging Face cross-encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, chunk.text) for chunk in chunks]
        logits = self.model.predict(pairs, show_progress_bar=False)
        return [round(sigmoid(float(val)), 6) for val in logits]


class LexicalOverlapReranker:
    """Lightweight deterministic reranker for offline tests and fast CI runs."""

    name = "lexical-overlap-reranker"

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return [0.0 for _ in chunks]
        scores: list[float] = []
        for chunk in chunks:
            c_tokens = set(tokenize(chunk.text))
            overlap = len(q_tokens & c_tokens) / len(q_tokens)
            scores.append(round(overlap, 6))
        return scores


def build_reranker(
    use_offline: bool = False,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> Reranker:
    if use_offline:
        return LexicalOverlapReranker()
    return CrossEncoderReranker(model_name=model_name)


def reciprocal_rank_fusion(
    dense_hits: list[Chunk],
    bm25_hits: list[Chunk],
    rrf_k: int = 60,
    top_k_fused: int = 10,
) -> list[RetrievedChunk]:
    """Combine dense and sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
    by_id: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense_hits, start=1):
        entry = by_id.setdefault(chunk.chunk_id, RetrievedChunk(chunk=chunk))
        entry.dense_rank = rank
        entry.rrf_score += 1.0 / (rrf_k + rank)

    for rank, chunk in enumerate(bm25_hits, start=1):
        entry = by_id.setdefault(chunk.chunk_id, RetrievedChunk(chunk=chunk))
        entry.bm25_rank = rank
        entry.rrf_score += 1.0 / (rrf_k + rank)

    fused = sorted(by_id.values(), key=lambda item: item.rrf_score, reverse=True)
    return fused[:top_k_fused]


def _matches_filter(
    chunk: Chunk,
    doc_id: Optional[str] = None,
    version: Optional[str] = None,
    release: Optional[str] = None,
) -> bool:
    if doc_id and chunk.doc_id != doc_id:
        return False
    if version and chunk.version != version:
        return False
    if release and chunk.release != release:
        return False
    return True


def _build_qdrant_filter(
    doc_id: Optional[str] = None,
    version: Optional[str] = None,
    release: Optional[str] = None,
) -> Optional[models.Filter]:
    conditions: list[models.Condition] = []
    if doc_id:
        conditions.append(
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
        )
    if version:
        conditions.append(
            models.FieldCondition(key="version", match=models.MatchValue(value=version))
        )
    if release:
        conditions.append(
            models.FieldCondition(key="release", match=models.MatchValue(value=release))
        )
    return models.Filter(must=conditions) if conditions else None


class HybridRetriever:
    """Manages Qdrant storage, BM25 keyword index, RRF fusion, and reranking."""

    def __init__(
        self,
        qdrant_path: Path,
        collection_name: str,
        embedder: Embedder,
        reranker: Reranker,
        rrf_k: int = 60,
        qdrant_url: str = "",
        qdrant_api_key: str = "",
        vector_backend: str = "qdrant",
        weaviate_url: str = "",
        weaviate_api_key: str = "",
        weaviate_collection: str = "TelecomStandards",
    ) -> None:
        self.vector_backend = vector_backend.lower().strip() or "qdrant"
        self.qdrant_path = qdrant_path
        self.qdrant_url = qdrant_url.strip()
        self.collection_name = collection_name
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.client: Optional[QdrantClient] = None
        self.weaviate_store: Optional[WeaviateVectorStore] = None

        if self.vector_backend == "weaviate":
            self.weaviate_store = WeaviateVectorStore(
                cluster_url=weaviate_url,
                api_key=weaviate_api_key,
                collection_name=weaviate_collection,
                vector_dim=self.embedder.dimension,
            )
            self.collection_name = self.weaviate_store.collection_name
        elif self.vector_backend == "qdrant":
            if self.qdrant_url:
                self.client = QdrantClient(
                    url=self.qdrant_url,
                    api_key=qdrant_api_key.strip() or None,
                )
            else:
                self.qdrant_path.mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=str(self.qdrant_path))
            self._ensure_collection()
        else:
            raise ValueError(
                f"Invalid VECTOR_BACKEND '{vector_backend}'. Expected one of: qdrant, weaviate."
            )

        self._chunks: list[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self.rebuild_bm25_index()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.embedder.dimension,
                    distance=models.Distance.COSINE,
                ),
            )
        else:
            info = self.client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            existing_dim = getattr(vectors_cfg, "size", None)
            if existing_dim is not None and int(existing_dim) != int(self.embedder.dimension):
                raise ValueError(
                    f"Qdrant collection '{self.collection_name}' has vector size {existing_dim}, "
                    f"but embedding model '{self.embedder.model_name}' produces size {self.embedder.dimension}. "
                    "Existing data was not deleted. Use a new QDRANT_COLLECTION name, switch back to a "
                    "matching embedding model, or manually delete/recreate the collection."
                )

        if self.qdrant_url:
            for field in ("doc_id", "version", "release"):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def count_chunks(self) -> int:
        if self.weaviate_store is not None:
            return self.weaviate_store.count_chunks()
        assert self.client is not None
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count or 0)

    def delete_chunk_ids(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        if self.weaviate_store is not None:
            self.weaviate_store.delete_chunk_ids(chunk_ids)
            return
        assert self.client is not None
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(points=chunk_ids),
        )

    def upsert_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        if not chunks:
            return
        step = max(1, batch_size)
        for start in range(0, len(chunks), step):
            batch = chunks[start : start + step]
            vectors = self.embedder.embed_texts([c.text for c in batch])
            if self.weaviate_store is not None:
                self.weaviate_store.upsert_chunks(batch, vectors)
                continue
            assert self.client is not None
            points = [
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload=chunk.model_dump(),
                )
                for chunk, vector in zip(batch, vectors)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)

    def rebuild_bm25_index(self) -> None:
        """Load all chunk payloads from the vector store so BM25 stays synchronized on restart."""
        if self.weaviate_store is not None:
            all_chunks = self.weaviate_store.scroll_all_chunks()
        else:
            assert self.client is not None
            all_chunks = []
            offset = None
            while True:
                records, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    if record.payload:
                        all_chunks.append(Chunk(**record.payload))
                if offset is None:
                    break

        self._chunks = all_chunks
        if all_chunks:
            tokenized_corpus = [tokenize(c.text) for c in all_chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def _dense_search(
        self,
        query: str,
        top_k: int,
        doc_id: Optional[str] = None,
        version: Optional[str] = None,
        release: Optional[str] = None,
    ) -> list[Chunk]:
        query_vec = self.embedder.embed_texts([query])[0]
        if self.weaviate_store is not None:
            return self.weaviate_store.dense_search(
                query_vec=query_vec,
                top_k=top_k,
                doc_id=doc_id,
                version=version,
                release=release,
            )
        assert self.client is not None
        q_filter = _build_qdrant_filter(doc_id=doc_id, version=version, release=release)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [Chunk(**pt.payload) for pt in response.points if pt.payload]

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        doc_id: Optional[str] = None,
        version: Optional[str] = None,
        release: Optional[str] = None,
    ) -> list[Chunk]:
        if not self._bm25 or not self._chunks:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            zip(self._chunks, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        hits: list[Chunk] = []
        for chunk, score in ranked:
            if float(score) <= 0.0:
                continue
            if not _matches_filter(chunk, doc_id=doc_id, version=version, release=release):
                continue
            hits.append(chunk)
            if len(hits) >= top_k:
                break
        return hits

    def search(
        self,
        query: str,
        top_k_dense: int = 8,
        top_k_bm25: int = 8,
        top_k_fused: int = 10,
        top_k_final: int = 4,
        doc_id: Optional[str] = None,
        version: Optional[str] = None,
        release: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        dense_hits = self._dense_search(
            query, top_k=top_k_dense, doc_id=doc_id, version=version, release=release
        )
        bm25_hits = self._bm25_search(
            query, top_k=top_k_bm25, doc_id=doc_id, version=version, release=release
        )

        fused = reciprocal_rank_fusion(
            dense_hits, bm25_hits, rrf_k=self.rrf_k, top_k_fused=top_k_fused
        )
        if not fused:
            return []

        rerank_scores = self.reranker.score(query, [item.chunk for item in fused])
        for item, score in zip(fused, rerank_scores):
            item.rerank_score = score

        fused.sort(key=lambda item: (item.rerank_score, item.rrf_score), reverse=True)
        return fused[:top_k_final]

    def close(self) -> None:
        if self.weaviate_store is not None:
            self.weaviate_store.close()
        elif self.client is not None:
            self.client.close()
