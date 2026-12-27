from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel, Field

from ..models.domain import RetrievedChunk
from .llm_client import LLMProvider

logger = logging.getLogger(__name__)


class PassageScore(BaseModel):
    index: int = Field(..., description="0-based index of the candidate passage")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score from 0.0 (irrelevant) to 1.0 (directly answers)")


class BatchRerankOutput(BaseModel):
    scores: list[PassageScore] = Field(default_factory=list)


def is_local_cross_encoder_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def reorder_lost_in_middle(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """
    Mitigate the 'Lost in the Middle' phenomenon by placing the strongest chunks
    at the start and end of the prompt context window.
    Example order for [0, 1, 2, 3, 4]: [0, 2, 4, 3, 1].
    """
    if len(chunks) <= 2:
        return list(chunks)
    front: list[RetrievedChunk] = []
    back: list[RetrievedChunk] = []
    for idx, chunk in enumerate(chunks):
        if idx % 2 == 0:
            front.append(chunk)
        else:
            back.append(chunk)
    return front + list(reversed(back))


class RerankerService:
    """
    Two-tier reranker:
    1. Optional local Cross-Encoder (sentence-transformers) when installed & enabled.
    2. Built-in Gemini batch relevance reranker (single structured JSON call, zero extra deps).
    Falls back cleanly to RRF order on error.
    """

    def __init__(
        self,
        llm: Optional[LLMProvider] = None,
        use_local_cross_encoder: bool = False,
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.llm = llm
        self.use_local_cross_encoder = use_local_cross_encoder
        self.cross_encoder_model_name = cross_encoder_model
        self._cross_encoder = None

    def _get_cross_encoder(self):
        if self._cross_encoder is None and self.use_local_cross_encoder:
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(self.cross_encoder_model_name)
            except Exception as exc:
                logger.warning("Local CrossEncoder unavailable (%s); using LLM reranker.", exc)
                self.use_local_cross_encoder = False
        return self._cross_encoder

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 6,
        min_score: float = 0.0,
    ) -> tuple[list[RetrievedChunk], str]:
        if not candidates:
            return [], "none"

        # Tier 1: Optional local Cross-Encoder
        if self.use_local_cross_encoder:
            encoder = self._get_cross_encoder()
            if encoder is not None:
                try:
                    pairs = [(query, c.chunk.search_text) for c in candidates]
                    raw_scores = encoder.predict(pairs)
                    # Normalize logits via sigmoid to [0, 1].
                    import math

                    for candidate, raw in zip(candidates, raw_scores):
                        val = float(raw)
                        sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, val))))
                        candidate.rerank_score = sig
                        candidate.final_score = sig
                    ranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)
                    filtered = [c for c in ranked if c.final_score >= min_score]
                    return (filtered or ranked[:1])[:top_k], "local_cross_encoder"
                except Exception as exc:
                    logger.warning("CrossEncoder rerank failed (%s); falling back to LLM reranker.", exc)

        # Tier 2: Built-in Gemini batch structured reranker
        if self.llm is not None:
            try:
                passages_block = []
                for idx, candidate in enumerate(candidates):
                    snippet = candidate.chunk.text[:700].replace("\n", " ")
                    passages_block.append(
                        f"[{idx}] ({candidate.chunk.filename}, Page {candidate.chunk.page}): {snippet}"
                    )
                prompt = (
                    "Score how relevant each candidate passage is for answering the user's question.\n"
                    "Use 0.0 for completely irrelevant, 0.3-0.5 for tangentially related, "
                    "0.6-0.8 for useful partial evidence, and 0.9-1.0 for direct strong evidence.\n"
                    "Return a score for EVERY passage index.\n\n"
                    f"Question: {query}\n\n"
                    "Passages:\n" + "\n\n".join(passages_block)
                )
                result = self.llm.generate_structured(
                    prompt=prompt,
                    schema=BatchRerankOutput,
                    system_instruction="You are a strict, calibrated information retrieval reranker.",
                    temperature=0.0,
                )
                score_map = {item.index: float(item.score) for item in result.scores}
                for idx, candidate in enumerate(candidates):
                    if idx in score_map:
                        score = max(0.0, min(1.0, score_map[idx]))
                        candidate.rerank_score = score
                        candidate.final_score = score
                    else:
                        candidate.rerank_score = 0.0
                        candidate.final_score = 0.0

                ranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)
                filtered = [c for c in ranked if c.final_score >= min_score]
                return filtered[:top_k], "llm_batch_reranker"
            except Exception as exc:
                logger.warning("LLM batch rerank failed (%s); preserving RRF ranking.", exc)

        return candidates[:top_k], "rrf_fallback"
