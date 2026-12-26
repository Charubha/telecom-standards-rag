"""Central configuration loaded from environment variables or .env."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths & Vector Store backend ("qdrant" or "weaviate")
    vector_backend: str = "qdrant"
    corpus_dir: Path = Path("data/corpus")
    qdrant_path: Path = Path("storage/qdrant")
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    index_manifest_path: Path = Path("storage/index_manifest.json")
    qdrant_collection: str = "telecom_standards"

    # Weaviate Cloud settings (used when VECTOR_BACKEND=weaviate)
    weaviate_url: str = ""
    weaviate_api_key: str = ""
    weaviate_collection: str = "TelecomStandards"

    # Chunking & parsing
    max_chunk_chars: int = 900
    chunk_overlap_chars: int = 120
    pdf_parser: str = "pymupdf4llm"

    # Embeddings & Reranking ("local", "cloudflare", or "offline")
    embedding_backend: str = "local"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cloudflare_embedding_model: str = "@cf/baai/bge-base-en-v1.5"
    cloudflare_embedding_dim: int = 768
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_offline_embedder: bool = False
    offline_embedding_dim: int = 384

    # Hybrid retrieval & abstention
    top_k_dense: int = 12
    top_k_bm25: int = 12
    top_k_fused: int = 16
    top_k_final: int = 6
    rrf_k: int = 60
    min_rerank_score: float = 0.15

    # Optional API key protecting POST /ingest (empty = disabled for local dev)
    ingest_api_key: str = ""

    # LLM Generation ("auto", "cloudflare", "gemini", or "extractive")
    llm_backend: str = "auto"
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_model: str = "@cf/meta/llama-3.1-8b-instruct-fast"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_seconds: float = 20.0


settings = Settings()
