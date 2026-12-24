"""FastAPI service exposing ingestion, document listing, health, and grounded Q&A."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException

from app.config import Settings, settings
from app.pipeline import RAGPipeline
from app.schemas import IngestRequest, IngestResponse, QueryRequest, QueryResponse


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    active_settings = custom_settings or settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipeline = RAGPipeline(config=active_settings)
        app.state.pipeline = pipeline
        try:
            yield
        finally:
            pipeline.close()

    app = FastAPI(
        title="Telecommunications Standards Retrieval System",
        description=(
            "Citation-grounded hybrid RAG service (Qdrant + BM25 + RRF + Cross-Encoder) "
            "for 3GPP specifications and Samsung 6G research documents."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    def get_pipeline() -> RAGPipeline:
        return app.state.pipeline

    @app.get("/health")
    def health() -> dict:
        pipeline = get_pipeline()
        return {
            "status": "ok",
            "collection": active_settings.qdrant_collection,
            "indexed_chunks": pipeline.retriever.count_chunks(),
            "indexed_documents": len(pipeline.manifest.entries),
            "llm_backend": (
                "gemini"
                if active_settings.llm_backend == "gemini"
                or (active_settings.llm_backend == "auto" and active_settings.gemini_api_key)
                else "extractive"
            ),
            "offline_embedder": active_settings.use_offline_embedder,
        }

    @app.get("/documents")
    def documents() -> dict:
        docs = get_pipeline().list_documents()
        return {"count": len(docs), "documents": docs}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        corpus_path = Path(request.corpus_dir) if request.corpus_dir else None
        try:
            return get_pipeline().ingest(
                corpus_dir=corpus_path,
                force_reindex=request.force_reindex,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        return get_pipeline().query(request)

    return app


app = create_app()
