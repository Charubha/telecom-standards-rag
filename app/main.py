"""FastAPI service exposing ingestion, document listing, health, and grounded Q&A."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.cloudflare import CloudflareAPIError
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

    @app.exception_handler(CloudflareAPIError)
    async def cloudflare_error_handler(request: Request, exc: CloudflareAPIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    def get_pipeline() -> RAGPipeline:
        return app.state.pipeline

    @app.get("/health")
    def health() -> dict:
        pipeline = get_pipeline()
        backend_cfg = active_settings.llm_backend.lower()
        has_cf = bool(
            active_settings.cloudflare_account_id and active_settings.cloudflare_api_token
        )
        if backend_cfg == "cloudflare" or (backend_cfg == "auto" and has_cf):
            active_llm = "cloudflare" if has_cf else "extractive-fallback"
        elif backend_cfg == "gemini" or (
            backend_cfg == "auto" and active_settings.gemini_api_key
        ):
            active_llm = "gemini" if active_settings.gemini_api_key else "extractive-fallback"
        else:
            active_llm = "extractive"

        embed_backend = (
            "offline"
            if active_settings.use_offline_embedder
            else active_settings.embedding_backend.lower()
        )
        return {
            "status": "ok",
            "collection": active_settings.qdrant_collection,
            "qdrant_mode": "remote" if active_settings.qdrant_url.strip() else "local",
            "indexed_chunks": pipeline.retriever.count_chunks(),
            "indexed_documents": len(pipeline.manifest.entries),
            "llm_backend": active_llm,
            "embedding_backend": embed_backend,
            "embedding_model": pipeline.embedder.model_name,
            "offline_embedder": active_settings.use_offline_embedder,
        }

    @app.get("/documents")
    def documents() -> dict:
        docs = get_pipeline().list_documents()
        return {"count": len(docs), "documents": docs}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        corpus_path: Optional[Path] = None
        if request.corpus_dir:
            allowed_root = active_settings.corpus_dir.resolve()
            requested = Path(request.corpus_dir).resolve()
            if not requested.is_relative_to(allowed_root):
                raise HTTPException(
                    status_code=400,
                    detail="corpus_dir must be within the configured corpus folder.",
                )
            corpus_path = requested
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
