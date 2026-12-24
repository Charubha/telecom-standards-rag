"""Pydantic data models shared across ingestion, retrieval, generation, and API."""

from typing import Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    doc_id: str
    title: str
    source: str = "Unknown"
    version: str = "1.0"
    release: str = "unspecified"
    effective_date: str = ""
    file_path: str
    content_hash: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    version: str
    release: str
    section_path: str
    chunk_index: int
    text: str
    content_hash: str
    file_path: str

    @property
    def citation_label(self) -> str:
        return f"[{self.doc_id} v{self.version} | {self.section_path}]"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    label: str
    doc_id: str
    version: str
    release: str
    section_path: str
    snippet: str
    rerank_score: float


class IngestRequest(BaseModel):
    corpus_dir: Optional[str] = None
    force_reindex: bool = False


class IngestResponse(BaseModel):
    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    skipped_unchanged: list[str] = Field(default_factory=list)
    total_chunks_indexed: int = 0
    total_chunks_in_store: int = 0


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    doc_id: Optional[str] = None
    version: Optional[str] = None
    release: Optional[str] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    backend_used: str
    latency_ms: float
    retrieval_debug: list[dict] = Field(default_factory=list)
