from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repo root and backend directory regardless of current working directory.
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
REPO_ROOT = BACKEND_DIR.parent


def _resolve_env_files() -> tuple[str, ...]:
    candidates = [
        REPO_ROOT / ".env",
        BACKEND_DIR / ".env",
    ]
    return tuple(str(path) for path in candidates if path.is_file())


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env files."""

    model_config = SettingsConfigDict(
        env_file=_resolve_env_files() or None,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # API & Security
    app_name: str = "Doc Analysis & Theme Synthesis — Smart RAG API"
    app_version: str = "2.0.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    max_files_per_upload: int = Field(default=20, ge=1, le=100)
    max_question_length: int = Field(default=2000, ge=10, le=10000)
    log_level: str = "INFO"

    # Google Gemini Configuration
    google_api_key: str = Field(default="", description="Google Gemini API key")
    llm_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini chat/generation model ID (override via LLM_MODEL env var)",
    )
    embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Gemini embedding model ID (override via EMBEDDING_MODEL env var)",
    )
    embedding_dimension: int = Field(
        default=768,
        ge=128,
        le=3072,
        description="Matryoshka output dimensionality (768, 1536, or 3072 recommended)",
    )
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_retries: int = Field(default=3, ge=0, le=6)

    # Storage & Persistence
    data_dir: str = str(BACKEND_DIR / "data")
    persist_store: bool = True

    # Chunking Configuration (Hierarchical Parent-Child)
    parent_chunk_size: int = Field(default=1600, ge=400, le=8000)
    parent_chunk_overlap: int = Field(default=200, ge=0, le=2000)
    child_chunk_size: int = Field(default=480, ge=120, le=2000)
    child_chunk_overlap: int = Field(default=80, ge=0, le=500)
    enable_contextual_enrichment: bool = Field(
        default=False,
        description="When True, asks the LLM to prepend a brief contextual blurb to each child chunk at ingest time.",
    )
    max_contextual_chunks_per_doc: int = Field(default=60, ge=1, le=500)

    # Retrieval & Post-Processing Configuration
    dense_top_k: int = Field(default=12, ge=1, le=50)
    sparse_top_k: int = Field(default=12, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    dense_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    sparse_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    rerank_top_k: int = Field(default=6, ge=1, le=20)
    max_chunks_per_doc: int = Field(default=3, ge=1, le=10)
    min_relevance_score: float = Field(default=0.30, ge=0.0, le=1.0)
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)

    # Smart RAG Feature Defaults
    enable_query_rewrite: bool = True
    enable_multi_query: bool = True
    enable_hyde: bool = False
    enable_reranking: bool = True
    enable_crag: bool = True
    enable_grounding_check: bool = True
    use_local_cross_encoder: bool = False
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Optional OCR override (empty = auto-detect via PATH)
    tesseract_cmd: Optional[str] = None

    @property
    def store_dir(self) -> Path:
        return Path(self.data_dir) / "store"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def effective_api_key(self) -> str:
        return (
            self.google_api_key
            or os.getenv("GOOGLE_API_KEY", "")
            or os.getenv("GEMINI_API_KEY", "")
        ).strip()


def configure_logging(level: str = "INFO") -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


settings = Settings()
