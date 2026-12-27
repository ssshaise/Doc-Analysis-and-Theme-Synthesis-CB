from __future__ import annotations

import hashlib
import logging
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import UploadFile

from ...api.schemas import UploadedFileResult
from ...config import Settings
from ..models.domain import DocumentRecord
from .chunker import HierarchicalChunker
from .hybrid_store import HybridVectorStore
from .llm_client import EmbeddingProvider, LLMProvider
from .parsers import SUPPORTED_EXTENSIONS, parse_document, sanitize_filename

logger = logging.getLogger(__name__)


@dataclass
class IngestionSummary:
    results: list[UploadedFileResult]
    indexed_count: int
    skipped_count: int
    total_documents: int
    total_chunks: int


class IngestionService:
    """
    Safe, incremental document ingestion pipeline:
    - Filename sanitization (blocks path traversal)
    - File size & batch count enforcement
    - SHA-256 content deduplication
    - Format-aware parsing (PDF + tables, TXT, MD, DOCX, OCR images)
    - Hierarchical Parent-Child chunking + optional contextual enrichment
    - Batched dense embeddings + persistent hybrid FAISS/BM25 indexing
    """

    def __init__(
        self,
        settings: Settings,
        store: HybridVectorStore,
        embedder: EmbeddingProvider,
        llm: Optional[LLMProvider] = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.chunker = HierarchicalChunker(
            parent_chunk_size=settings.parent_chunk_size,
            parent_chunk_overlap=settings.parent_chunk_overlap,
            child_chunk_size=settings.child_chunk_size,
            child_chunk_overlap=settings.child_chunk_overlap,
            enable_contextual_enrichment=settings.enable_contextual_enrichment,
            max_contextual_chunks_per_doc=settings.max_contextual_chunks_per_doc,
            llm=llm,
        )

    def ingest_uploads(self, files: list[UploadFile]) -> IngestionSummary:
        if len(files) > self.settings.max_files_per_upload:
            raise ValueError(
                f"Too many files in one upload ({len(files)}). Maximum allowed is {self.settings.max_files_per_upload}."
            )

        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        results: list[UploadedFileResult] = []
        indexed_count = 0
        skipped_count = 0

        with tempfile.TemporaryDirectory(prefix="rag_ingest_") as temp_dir:
            temp_root = Path(temp_dir)

            for upload in files:
                raw_name = upload.filename or "document"
                safe_name = sanitize_filename(raw_name)
                ext = Path(safe_name).suffix.lower()

                if ext not in SUPPORTED_EXTENSIONS:
                    skipped_count += 1
                    results.append(
                        UploadedFileResult(
                            filename=safe_name,
                            status="skipped",
                            message=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
                        )
                    )
                    continue

                content = upload.file.read(max_bytes + 1)
                if len(content) > max_bytes:
                    skipped_count += 1
                    results.append(
                        UploadedFileResult(
                            filename=safe_name,
                            status="skipped",
                            message=f"File exceeds {self.settings.max_upload_size_mb} MB size limit.",
                        )
                    )
                    continue

                if not content:
                    skipped_count += 1
                    results.append(
                        UploadedFileResult(
                            filename=safe_name,
                            status="skipped",
                            message="File is empty.",
                        )
                    )
                    continue

                file_hash = hashlib.sha256(content).hexdigest()
                existing = self.store.has_file_hash(file_hash)
                if existing is not None:
                    skipped_count += 1
                    results.append(
                        UploadedFileResult(
                            doc_id=existing.doc_id,
                            filename=safe_name,
                            status="duplicate",
                            num_pages=existing.num_pages,
                            num_parents=existing.num_parents,
                            num_chunks=existing.num_chunks,
                            message=f"Already indexed as '{existing.filename}' (duplicate content).",
                        )
                    )
                    continue

                # Write using a UUID prefix to guarantee zero filename collisions inside temp_dir.
                temp_path = temp_root / f"{uuid.uuid4().hex}_{safe_name}"
                temp_path.write_bytes(content)

                try:
                    sections = parse_document(temp_path, tesseract_cmd=self.settings.tesseract_cmd)
                    if not sections:
                        skipped_count += 1
                        results.append(
                            UploadedFileResult(
                                filename=safe_name,
                                status="skipped",
                                message="No extractable text found in document.",
                            )
                        )
                        continue

                    doc_id = uuid.uuid4().hex[:12]
                    parents, children = self.chunker.chunk_sections(
                        doc_id=doc_id,
                        filename=safe_name,
                        sections=sections,
                    )
                    if not children:
                        skipped_count += 1
                        results.append(
                            UploadedFileResult(
                                filename=safe_name,
                                status="skipped",
                                message="Document produced zero indexable chunks.",
                            )
                        )
                        continue

                    vectors = self.embedder.embed_documents([c.search_text for c in children])
                    num_pages = len({s.page for s in sections})
                    record = DocumentRecord(
                        doc_id=doc_id,
                        filename=safe_name,
                        file_hash=file_hash,
                        file_type=ext.lstrip("."),
                        size_bytes=len(content),
                        num_pages=num_pages,
                        num_parents=len(parents),
                        num_chunks=len(children),
                    )
                    self.store.add_document(record, parents, children, vectors)
                    indexed_count += 1
                    logger.info(
                        "Indexed '%s' (doc_id=%s, pages=%d, parents=%d, chunks=%d)",
                        safe_name,
                        doc_id,
                        num_pages,
                        len(parents),
                        len(children),
                    )
                    results.append(
                        UploadedFileResult(
                            doc_id=doc_id,
                            filename=safe_name,
                            status="indexed",
                            num_pages=num_pages,
                            num_parents=len(parents),
                            num_chunks=len(children),
                            message=f"Indexed {len(children)} chunks across {num_pages} page(s)/section(s).",
                        )
                    )
                except Exception as exc:
                    logger.exception("Failed to process uploaded file '%s'", safe_name)
                    results.append(
                        UploadedFileResult(
                            filename=safe_name,
                            status="error",
                            message=str(exc),
                        )
                    )
                    skipped_count += 1

        return IngestionSummary(
            results=results,
            indexed_count=indexed_count,
            skipped_count=skipped_count,
            total_documents=self.store.total_documents,
            total_chunks=self.store.total_chunks,
        )
