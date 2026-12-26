"""Optional Weaviate Cloud vector store backend matching HybridRetriever's interface."""

from __future__ import annotations

from typing import Optional

from app.schemas import Chunk


def normalize_weaviate_url(raw_url: str) -> str:
    """Ensure bare Weaviate hostnames get an https:// scheme."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        return f"https://{cleaned}"
    return cleaned


class WeaviateVectorStore:
    """Stores precomputed embeddings and chunk metadata in Weaviate Cloud (BYO vectors)."""

    def __init__(
        self,
        cluster_url: str,
        api_key: str,
        collection_name: str = "TelecomStandards",
        vector_dim: int = 768,
    ) -> None:
        normalized_url = normalize_weaviate_url(cluster_url)
        if not normalized_url:
            raise ValueError("WEAVIATE_URL is required when VECTOR_BACKEND=weaviate.")
        if not api_key.strip():
            raise ValueError("WEAVIATE_API_KEY is required when VECTOR_BACKEND=weaviate.")

        import weaviate
        from weaviate.classes.init import Auth

        self.cluster_url = normalized_url
        self.collection_name = collection_name.strip() or "TelecomStandards"
        self.vector_dim = int(vector_dim)
        self.client = weaviate.connect_to_weaviate_cloud(
            cluster_url=self.cluster_url,
            auth_credentials=Auth.api_key(api_key.strip()),
        )
        try:
            if not self.client.is_ready():
                raise RuntimeError(f"Weaviate Cloud cluster at {self.cluster_url} is not ready.")
            self._ensure_collection()
            self.collection = self.client.collections.get(self.collection_name)
        except Exception:
            self.client.close()
            raise

    def _ensure_collection(self) -> None:
        from weaviate.classes.config import Configure, DataType, Property, Tokenization

        if self.client.collections.exists(self.collection_name):
            return

        # Use FIELD tokenization for exact-match metadata filters (e.g. "Rel-18", "3GPP-TS-38.300").
        properties = [
            Property(name="chunk_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="doc_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="title", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="version", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="release", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="section_path", data_type=DataType.TEXT),
            Property(name="chunk_index", data_type=DataType.INT),
            Property(name="text", data_type=DataType.TEXT),
            Property(name="content_hash", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="file_path", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
        ]

        # Omit vector_index_config so Weaviate Cloud picks its tier-allowed default (e.g. hfresh/hnsw).
        if hasattr(Configure, "Vectors") and hasattr(Configure.Vectors, "self_provided"):
            self.client.collections.create(
                name=self.collection_name,
                vector_config=Configure.Vectors.self_provided(),
                properties=properties,
            )
        else:
            self.client.collections.create(
                name=self.collection_name,
                vectorizer_config=Configure.Vectorizer.none(),
                properties=properties,
            )

    def is_ready(self) -> bool:
        return bool(self.client.is_ready())

    def count_chunks(self) -> int:
        agg = self.collection.aggregate.over_all(total_count=True)
        return int(agg.total_count or 0)

    def delete_chunk_ids(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        from weaviate.classes.query import Filter

        self.collection.data.delete_many(
            where=Filter.by_property("chunk_id").contains_any(chunk_ids)
        )

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        # Delete existing UUIDs before inserting so updates remain idempotent.
        with self.collection.batch.dynamic() as batch:
            for chunk, vector in zip(chunks, vectors):
                batch.add_object(
                    properties=chunk.model_dump(),
                    uuid=chunk.chunk_id,
                    vector=vector,
                )

    def scroll_all_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        for item in self.collection.iterator(include_vector=False):
            props = dict(item.properties or {})
            if not props:
                continue
            props.setdefault("chunk_id", str(item.uuid))
            chunks.append(Chunk(**props))
        return chunks

    def _build_filter(
        self,
        doc_id: Optional[str] = None,
        version: Optional[str] = None,
        release: Optional[str] = None,
    ):
        from weaviate.classes.query import Filter

        filters = []
        if doc_id:
            filters.append(Filter.by_property("doc_id").equal(doc_id))
        if version:
            filters.append(Filter.by_property("version").equal(version))
        if release:
            filters.append(Filter.by_property("release").equal(release))
        if not filters:
            return None
        combined = filters[0]
        for flt in filters[1:]:
            combined = combined & flt
        return combined

    def dense_search(
        self,
        query_vec: list[float],
        top_k: int,
        doc_id: Optional[str] = None,
        version: Optional[str] = None,
        release: Optional[str] = None,
    ) -> list[Chunk]:
        w_filter = self._build_filter(doc_id=doc_id, version=version, release=release)
        res = self.collection.query.near_vector(
            near_vector=query_vec,
            limit=top_k,
            filters=w_filter,
        )
        hits: list[Chunk] = []
        for obj in res.objects or []:
            props = dict(obj.properties or {})
            if not props:
                continue
            props.setdefault("chunk_id", str(obj.uuid))
            hits.append(Chunk(**props))
        return hits

    def close(self) -> None:
        self.client.close()
