"""FastAPI service exposing ingestion, document listing, health, and grounded Q&A."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hmac
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.cloudflare import CloudflareAPIError
from app.config import Settings, settings
from app.pipeline import RAGPipeline
from app.schemas import IngestRequest, IngestResponse, QueryRequest, QueryResponse
from app.text_utils import resolve_llm_backend

STATIC_DIR = Path(__file__).resolve().parent / "static"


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
            "for telecommunications standards documents."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.exception_handler(CloudflareAPIError)
    async def cloudflare_error_handler(request: Request, exc: CloudflareAPIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    def get_pipeline() -> RAGPipeline:
        return app.state.pipeline

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def chat_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict:
        pipeline = get_pipeline()
        active_llm = resolve_llm_backend(
            llm_backend=active_settings.llm_backend,
            cloudflare_account_id=active_settings.cloudflare_account_id,
            cloudflare_api_token=active_settings.cloudflare_api_token,
            gemini_api_key=active_settings.gemini_api_key,
        )

        embed_backend = (
            "offline"
            if active_settings.use_offline_embedder
            else active_settings.embedding_backend.lower().strip()
        )
        vector_backend = active_settings.vector_backend.lower().strip() or "qdrant"
        store_mode = (
            "weaviate-cloud"
            if vector_backend == "weaviate"
            else ("remote" if active_settings.qdrant_url.strip() else "local")
        )
        return {
            "status": "ok",
            "vector_backend": vector_backend,
            "collection": pipeline.retriever.collection_name,
            "qdrant_mode": store_mode,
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
    def ingest(
        request: IngestRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> IngestResponse:
        if active_settings.ingest_api_key:
            provided = x_api_key or ""
            if not hmac.compare_digest(provided, active_settings.ingest_api_key):
                raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key.")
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
