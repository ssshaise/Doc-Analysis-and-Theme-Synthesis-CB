from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.endpoints import router as api_router
from .config import Settings, configure_logging, settings as default_settings
from .core.services.hybrid_store import HybridVectorStore
from .core.services.ingestion_service import IngestionService
from .core.services.llm_client import (
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    GeminiLLMProvider,
    LLMProvider,
)
from .core.services.query_pipeline import SmartQueryPipeline

logger = logging.getLogger(__name__)


def create_app(
    app_settings: Optional[Settings] = None,
    llm_provider: Optional[LLMProvider] = None,
    embedding_provider: Optional[EmbeddingProvider] = None,
    store: Optional[HybridVectorStore] = None,
) -> FastAPI:
    """Application factory enabling clean dependency injection for testing."""
    cfg = app_settings or default_settings
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "Starting %s v%s (LLM=%s, Embedding=%s, dim=%d, persist=%s)",
            cfg.app_name,
            cfg.app_version,
            cfg.llm_model,
            cfg.embedding_model,
            cfg.embedding_dimension,
            cfg.persist_store,
        )
        if not cfg.effective_api_key and llm_provider is None:
            logger.warning("GOOGLE_API_KEY is not set. API calls requiring Gemini will return HTTP 503.")
        yield
        logger.info("Shutting down %s", cfg.app_name)

    app = FastAPI(title=cfg.app_name, version=cfg.app_version, lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api_key = cfg.effective_api_key
    active_llm = llm_provider or GeminiLLMProvider(
        api_key=api_key,
        model=cfg.llm_model,
        default_temperature=cfg.llm_temperature,
        max_retries=cfg.llm_max_retries,
    )
    active_embedder = embedding_provider or GeminiEmbeddingProvider(
        api_key=api_key,
        model=cfg.embedding_model,
        output_dimensionality=cfg.embedding_dimension,
        max_retries=cfg.llm_max_retries,
    )
    active_store = store or HybridVectorStore(
        store_dir=cfg.store_dir,
        persist=cfg.persist_store,
        rrf_k=cfg.rrf_k,
        dense_weight=cfg.dense_weight,
        sparse_weight=cfg.sparse_weight,
    )

    app.state.settings = cfg
    app.state.store = active_store
    app.state.llm = active_llm
    app.state.embedder = active_embedder
    app.state.ingestion_service = IngestionService(
        settings=cfg,
        store=active_store,
        embedder=active_embedder,
        llm=active_llm,
    )
    app.state.query_pipeline = SmartQueryPipeline(
        settings=cfg,
        store=active_store,
        embedder=active_embedder,
        llm=active_llm,
    )

    app.include_router(api_router)

    @app.get("/", tags=["Root"])
    async def read_root() -> dict[str, str]:
        return {
            "message": f"Welcome to {cfg.app_name}",
            "version": cfg.app_version,
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()
