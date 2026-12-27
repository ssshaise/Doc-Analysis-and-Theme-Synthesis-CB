from __future__ import annotations

import logging
import re
from typing import Optional

from ..models.domain import ChildChunk, ParentChunk, ParsedSection
from .llm_client import LLMProvider

logger = logging.getLogger(__name__)


def _split_into_units(text: str) -> list[str]:
    """Split text into paragraph and sentence units without losing punctuation."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        # Keep Markdown tables together as an indivisible unit when reasonable.
        if para.lstrip().startswith("|") and "\n|" in para:
            units.append(para)
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", para) if s.strip()]
        units.extend(sentences if sentences else [para])
    return units


def _hard_split(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Fallback splitter for single sentences/tables larger than max_chars."""
    chunks: list[str] = []
    step = max(1, max_chars - overlap_chars)
    start = 0
    while start < len(text):
        piece = text[start : start + max_chars].strip()
        if piece:
            chunks.append(piece)
        if start + max_chars >= len(text):
            break
        start += step
    return chunks


def split_semantic_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack sentence/paragraph units up to chunk_size with tail overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    units = _split_into_units(cleaned)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(" ".join(current).strip())
                current = []
                current_len = 0
            chunks.extend(_hard_split(unit, chunk_size, chunk_overlap))
            continue

        projected = current_len + len(unit) + (1 if current else 0)
        if projected > chunk_size and current:
            chunks.append(" ".join(current).strip())
            # Build overlap from trailing units.
            overlap_units: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                if overlap_len + len(prev) + (1 if overlap_units else 0) > chunk_overlap:
                    break
                overlap_units.insert(0, prev)
                overlap_len += len(prev) + (1 if len(overlap_units) > 1 else 0)
            current = overlap_units + [unit]
            current_len = sum(len(u) for u in current) + max(0, len(current) - 1)
        else:
            current.append(unit)
            current_len = projected

    if current:
        chunks.append(" ".join(current).strip())

    return [c for c in chunks if c]


class HierarchicalChunker:
    """
    Implements Parent-Child chunking + Contextual Retrieval prefixing:
    - Large ParentChunks provide complete surrounding context for synthesis.
    - Small ChildChunks provide sharp, high-precision dense + sparse retrieval.
    - Each ChildChunk gets a structured context header (filename, section, page),
      and optionally an LLM-generated contextual summary blurb.
    """

    def __init__(
        self,
        parent_chunk_size: int = 1600,
        parent_chunk_overlap: int = 200,
        child_chunk_size: int = 480,
        child_chunk_overlap: int = 80,
        enable_contextual_enrichment: bool = False,
        max_contextual_chunks_per_doc: int = 60,
        llm: Optional[LLMProvider] = None,
    ) -> None:
        self.parent_chunk_size = parent_chunk_size
        self.parent_chunk_overlap = parent_chunk_overlap
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap
        self.enable_contextual_enrichment = enable_contextual_enrichment
        self.max_contextual_chunks_per_doc = max_contextual_chunks_per_doc
        self.llm = llm

    def _generate_contextual_blurb(self, filename: str, parent_text: str, child_text: str) -> str:
        """Optional Anthropic-style contextual retrieval prefix."""
        if not self.llm:
            return ""
        prompt = (
            f"Document: {filename}\n\n"
            f"<section>\n{parent_text[:2000]}\n</section>\n\n"
            f"<chunk>\n{child_text}\n</chunk>\n\n"
            "Write ONE short sentence (max 25 words) placing this chunk in context within "
            "the document so it can be retrieved accurately on its own. Output only that sentence."
        )
        try:
            return self.llm.generate_text(prompt, temperature=0.0).strip()
        except Exception as exc:
            logger.warning("Contextual enrichment failed for %s: %s", filename, exc)
            return ""

    def chunk_sections(
        self,
        doc_id: str,
        filename: str,
        sections: list[ParsedSection],
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        paragraph_counter = 0
        contextual_calls = 0

        for sec_idx, section in enumerate(sections, start=1):
            parent_texts = split_semantic_recursive(
                section.text,
                chunk_size=self.parent_chunk_size,
                chunk_overlap=self.parent_chunk_overlap,
            )
            for p_idx, parent_text in enumerate(parent_texts, start=1):
                parent_id = f"{doc_id}:p{sec_idx}_{p_idx}"
                parent = ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    filename=filename,
                    text=parent_text,
                    page_start=section.page,
                    page_end=section.page,
                    section_title=section.section_title,
                )
                parents.append(parent)

                child_texts = split_semantic_recursive(
                    parent_text,
                    chunk_size=self.child_chunk_size,
                    chunk_overlap=self.child_chunk_overlap,
                )
                for c_idx, child_text in enumerate(child_texts, start=1):
                    paragraph_counter += 1
                    header_parts = [f"Document: {filename}", f"Page: {section.page}"]
                    if section.section_title:
                        header_parts.append(f"Section: {section.section_title}")
                    header = " | ".join(header_parts)

                    context_prefix = ""
                    if (
                        self.enable_contextual_enrichment
                        and self.llm is not None
                        and contextual_calls < self.max_contextual_chunks_per_doc
                        and len(child_texts) > 1
                    ):
                        context_prefix = self._generate_contextual_blurb(
                            filename=filename,
                            parent_text=parent_text,
                            child_text=child_text,
                        )
                        contextual_calls += 1

                    search_parts = [f"[{header}]"]
                    if context_prefix:
                        search_parts.append(context_prefix)
                    search_parts.append(child_text)
                    search_text = "\n".join(search_parts)

                    children.append(
                        ChildChunk(
                            chunk_id=f"{parent_id}:c{c_idx}",
                            parent_id=parent_id,
                            doc_id=doc_id,
                            filename=filename,
                            text=child_text,
                            search_text=search_text,
                            page=section.page,
                            paragraph=paragraph_counter,
                            section_title=section.section_title,
                            context_prefix=context_prefix,
                            content_type=section.content_type,
                        )
                    )

        return parents, children
