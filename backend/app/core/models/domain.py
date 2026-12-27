from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional


@dataclass
class ParsedSection:
    """A contiguous unit of text extracted from a document (page, sheet, heading block, etc.)."""

    text: str
    page: int = 1
    section_title: str = ""
    content_type: Literal["text", "table", "ocr"] = "text"


@dataclass
class ParentChunk:
    """Broader context unit returned to the LLM once one of its child chunks matches."""

    parent_id: str
    doc_id: str
    filename: str
    text: str
    page_start: int
    page_end: int
    section_title: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_id": self.parent_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "text": self.text,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section_title": self.section_title,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParentChunk:
        return cls(**data)


@dataclass
class ChildChunk:
    """Fine-grained retrieval unit indexed in both FAISS (dense) and BM25 (sparse)."""

    chunk_id: str
    parent_id: str
    doc_id: str
    filename: str
    text: str
    search_text: str
    page: int
    paragraph: int
    section_title: str = ""
    context_prefix: str = ""
    content_type: str = "text"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "parent_id": self.parent_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "text": self.text,
            "search_text": self.search_text,
            "page": self.page,
            "paragraph": self.paragraph,
            "section_title": self.section_title,
            "context_prefix": self.context_prefix,
            "content_type": self.content_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChildChunk:
        return cls(**data)


@dataclass
class DocumentRecord:
    """Metadata describing an indexed document in the knowledge base."""

    doc_id: str
    filename: str
    file_hash: str
    file_type: str
    size_bytes: int
    num_pages: int
    num_parents: int
    num_chunks: int
    uploaded_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "file_hash": self.file_hash,
            "file_type": self.file_type,
            "size_bytes": self.size_bytes,
            "num_pages": self.num_pages,
            "num_parents": self.num_parents,
            "num_chunks": self.num_chunks,
            "uploaded_at": self.uploaded_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentRecord:
        return cls(**data)


@dataclass
class RetrievedChunk:
    """A candidate chunk flowing through retrieval, fusion, reranking, and expansion."""

    chunk: ChildChunk
    parent_text: str = ""
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0
    matched_queries: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        parts = [f"Page {self.chunk.page}", f"Para {self.chunk.paragraph}"]
        if self.chunk.section_title:
            parts.append(self.chunk.section_title)
        return ", ".join(parts)

    @property
    def effective_context(self) -> str:
        return self.parent_text or self.chunk.text
