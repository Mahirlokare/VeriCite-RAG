"""FastAPI application exposing VeriCite RAG, corpus management, and evaluation endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Settings, get_settings
from .evaluation import run_benchmark
from .ingestion import ingest_bytes, slugify_doc_id
from .pipeline import VeriCitePipeline
from .schemas import (
    DocumentChunk,
    DocumentInfo,
    EvalSummary,
    HealthResponse,
    QueryHistoryItem,
    QueryRequest,
    QueryResponse,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    resolved_settings = settings or get_settings()
    pipeline = VeriCitePipeline(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        pipeline.bootstrap_corpus()
        yield

    app = FastAPI(
        title="VeriCite API",
        description="Hybrid RAG with Claim-Level Hallucination Verification and Automated Evaluation",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.pipeline = pipeline
    app.state.settings = resolved_settings

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        docs = pipeline.retriever.list_documents()
        return HealthResponse(
            status="ok",
            version=__version__,
            doc_count=len(docs),
            chunk_count=len(pipeline.retriever.chunks),
            backends=pipeline.active_backends,
            offline_mode=resolved_settings.vericite_offline,
        )

    @app.post("/api/query", response_model=QueryResponse)
    def query_rag(payload: QueryRequest) -> QueryResponse:
        if not pipeline.retriever.chunks:
            raise HTTPException(status_code=400, detail="Corpus index is empty. Upload a document first.")
        return pipeline.run(payload)

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents() -> list[DocumentInfo]:
        return pipeline.retriever.list_documents()

    @app.get("/api/documents/{doc_id}/chunks", response_model=list[DocumentChunk])
    def get_document_chunks(doc_id: str) -> list[DocumentChunk]:
        chunks = pipeline.retriever.get_document_chunks(doc_id)
        if not chunks:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return chunks

    @app.post("/api/documents/upload", response_model=DocumentInfo)
    async def upload_document(file: UploadFile = File(...)) -> DocumentInfo:
        filename = file.filename or "uploaded_document.txt"
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        try:
            doc_id = slugify_doc_id(filename)
            chunks = ingest_bytes(
                filename=filename,
                content=content,
                doc_id=doc_id,
                target_words=resolved_settings.chunk_target_words,
                overlap_words=resolved_settings.chunk_overlap_words,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not chunks:
            raise HTTPException(status_code=400, detail="No extractable text found in uploaded document.")

        pipeline.retriever.add_chunks(chunks)
        pipeline.retriever.save()
        docs = [d for d in pipeline.retriever.list_documents() if d.doc_id == doc_id]
        return docs[0]

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, str | int]:
        removed = pipeline.retriever.delete_document(doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        pipeline.retriever.save()
        return {"deleted_doc_id": doc_id, "chunks_removed": removed}

    @app.get("/api/eval/results", response_model=EvalSummary | None)
    def get_eval_results() -> EvalSummary | None:
        path = resolved_settings.eval_results_path
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return EvalSummary(**data)

    @app.post("/api/eval/run", response_model=EvalSummary)
    def run_live_eval() -> EvalSummary:
        if not resolved_settings.benchmark_path.exists():
            raise HTTPException(status_code=404, detail="Benchmark file not found.")
        return run_benchmark(pipeline)

    @app.get("/api/history", response_model=list[QueryHistoryItem])
    def get_history() -> list[QueryHistoryItem]:
        return list(pipeline.history)

    # Serve built React static files when present (single-container deployment).
    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dist.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            candidate = frontend_dist / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(frontend_dist / "index.html")

    return app


app = create_app()
