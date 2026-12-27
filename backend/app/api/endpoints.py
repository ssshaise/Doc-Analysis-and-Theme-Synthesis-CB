from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ..core.services.hybrid_store import HybridVectorStore
from ..core.services.ingestion_service import IngestionService
from ..core.services.llm_client import ConfigurationError
from ..core.services.parsers import is_ocr_available
from ..core.services.query_pipeline import SmartQueryPipeline
from ..core.services.reranker import is_local_cross_encoder_available
from .schemas import (
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_store(request: Request) -> HybridVectorStore:
    return request.app.state.store


def _get_ingestion(request: Request) -> IngestionService:
    return request.app.state.ingestion_service


def _get_pipeline(request: Request) -> SmartQueryPipeline:
    return request.app.state.query_pipeline


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request) -> HealthResponse:
    cfg = request.app.state.settings
    store = _get_store(request)
    api_ok = bool(cfg.effective_api_key)
    return HealthResponse(
        status="ok" if api_ok else "degraded",
        version=cfg.app_version,
        api_key_configured=api_ok,
        llm_model=cfg.llm_model,
        embedding_model=cfg.embedding_model,
        embedding_dimension=cfg.embedding_dimension,
        ocr_available=is_ocr_available(cfg.tesseract_cmd),
        local_cross_encoder_available=is_local_cross_encoder_available(),
        total_documents=store.total_documents,
        total_chunks=store.total_chunks,
        persist_store=cfg.persist_store,
    )


@router.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents(request: Request) -> DocumentListResponse:
    store = _get_store(request)
    records = store.list_documents()
    return DocumentListResponse(
        documents=[
            DocumentInfo(
                doc_id=r.doc_id,
                filename=r.filename,
                file_type=r.file_type,
                size_bytes=r.size_bytes,
                num_pages=r.num_pages,
                num_parents=r.num_parents,
                num_chunks=r.num_chunks,
                uploaded_at=r.uploaded_at,
            )
            for r in records
        ],
        total_documents=store.total_documents,
        total_chunks=store.total_chunks,
    )


@router.delete("/documents/{doc_id}", tags=["Documents"])
async def delete_document(doc_id: str, request: Request) -> dict[str, object]:
    store = _get_store(request)
    deleted = await run_in_threadpool(store.delete_document, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {
        "message": f"Deleted document '{doc_id}'.",
        "total_documents": store.total_documents,
        "total_chunks": store.total_chunks,
    }


@router.delete("/documents", tags=["Documents"])
async def clear_documents(request: Request) -> dict[str, object]:
    store = _get_store(request)
    await run_in_threadpool(store.clear)
    return {
        "message": "Knowledge base cleared.",
        "total_documents": 0,
        "total_chunks": 0,
    }


@router.post("/upload/", response_model=UploadResponse, tags=["Documents"])
async def upload_documents(files: list[UploadFile], request: Request) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    ingestion = _get_ingestion(request)
    try:
        summary = await run_in_threadpool(ingestion.ingest_uploads, files)
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled upload error")
        raise HTTPException(status_code=500, detail=f"Document processing failed: {exc}") from exc

    if summary.indexed_count == 0 and summary.skipped_count > 0:
        details = "; ".join(f"{r.filename}: {r.message}" for r in summary.results)
        return UploadResponse(
            message=f"No new documents were indexed. {details}",
            indexed_count=0,
            skipped_count=summary.skipped_count,
            total_documents=summary.total_documents,
            total_chunks=summary.total_chunks,
            results=summary.results,
        )

    return UploadResponse(
        message=(
            f"Indexed {summary.indexed_count} document(s)"
            + (f", skipped {summary.skipped_count}" if summary.skipped_count else "")
            + f". Knowledge base now holds {summary.total_documents} document(s) ({summary.total_chunks} chunks)."
        ),
        indexed_count=summary.indexed_count,
        skipped_count=summary.skipped_count,
        total_documents=summary.total_documents,
        total_chunks=summary.total_chunks,
        results=summary.results,
    )


@router.post("/query/", response_model=QueryResponse, tags=["Query"])
async def process_query(payload: QueryRequest, request: Request) -> QueryResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    cfg = request.app.state.settings
    if len(question) > cfg.max_question_length:
        raise HTTPException(
            status_code=400,
            detail=f"Question exceeds max length of {cfg.max_question_length} characters.",
        )

    pipeline = _get_pipeline(request)
    try:
        return await run_in_threadpool(
            pipeline.run,
            question,
            payload.chat_history,
            payload.options,
        )
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled query error")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {exc}") from exc
