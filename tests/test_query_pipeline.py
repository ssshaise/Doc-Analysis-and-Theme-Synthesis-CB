from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from backend.app.api.schemas import QueryOptions
from backend.app.config import Settings
from backend.app.core.models.domain import ChildChunk, DocumentRecord, ParentChunk
from backend.app.core.services.hybrid_store import HybridVectorStore
from backend.app.core.services.query_pipeline import (
    ExtractedEvidenceItem,
    GroundingAuditOutput,
    QueryPlanOutput,
    SmartQueryPipeline,
    SynthesisOutput,
    ThemeItemOutput,
)
from backend.app.core.services.reranker import BatchRerankOutput, PassageScore, reorder_lost_in_middle

T = TypeVar("T", bound=BaseModel)


class FakeEmbedder:
    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if "solar" in low or "renewable" in low else 0.05,
            1.0 if "cost" in low or "price" in low else 0.05,
            1.0 if "grid" in low or "battery" in low else 0.05,
            0.1,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FakeLLM:
    def __init__(self, crag_first_low: bool = False) -> None:
        self.rerank_calls = 0
        self.crag_first_low = crag_first_low

    def generate_text(self, prompt: str, system_instruction=None, temperature=None) -> str:
        return "Hypothetical passage about solar grid battery costs."

    def generate_structured(self, prompt: str, schema: Type[T], system_instruction=None, temperature=None) -> T:
        name = schema.__name__
        if name == "QueryPlanOutput":
            return QueryPlanOutput(
                intent="thematic",
                standalone_query="What themes link solar cost and grid storage?",
                expanded_queries=["renewable energy battery storage economics"],
                hyde_passage="Solar and battery storage costs have dropped across modern electrical grids.",
            )  # type: ignore[return-value]
        if name == "BatchRerankOutput":
            self.rerank_calls += 1
            if self.crag_first_low and self.rerank_calls == 1:
                return BatchRerankOutput(scores=[PassageScore(index=0, score=0.2), PassageScore(index=1, score=0.1)])  # type: ignore[return-value]
            return BatchRerankOutput(scores=[PassageScore(index=0, score=0.92), PassageScore(index=1, score=0.84)])  # type: ignore[return-value]
        if name == "RetryQueries":
            return schema.model_validate({"queries": ["solar battery price trends"]})
        if name == "SynthesisOutput":
            return SynthesisOutput(
                sufficient_evidence=True,
                executive_answer="Falling solar and battery costs are accelerating grid modernization.",
                individual_answers=[
                    ExtractedEvidenceItem(
                        evidence_index=0,
                        relevant=True,
                        extracted_answer="Solar generation costs fell sharply with utility-scale deployment.",
                        supporting_quote="solar costs fell by 30%",
                    ),
                    ExtractedEvidenceItem(
                        evidence_index=1,
                        relevant=True,
                        extracted_answer="Battery storage stabilizes renewable grid output during peak demand.",
                        supporting_quote="battery storage stabilizes the grid",
                    ),
                ],
                synthesized_themes=[
                    ThemeItemOutput(
                        theme="Cost-Driven Grid Transition",
                        supporting_documents=["energy_a.txt", "energy_b.txt", "hallucinated.pdf"],
                        highlight="Lower solar and storage prices mutually reinforce reliable clean grid adoption.",
                        confidence="high",
                    )
                ],
            )  # type: ignore[return-value]
        if name == "GroundingAuditOutput":
            return GroundingAuditOutput(
                grounded=True,
                grounding_score=0.95,
                unsupported_claims=[],
                supported_evidence_indices=[0, 1],
            )  # type: ignore[return-value]
        raise AssertionError(f"Unexpected schema requested: {name}")


def _seed_store() -> HybridVectorStore:
    store = HybridVectorStore(persist=False)
    for idx, (fname, txt) in enumerate(
        [
            ("energy_a.txt", "Utility solar costs fell by 30% over the last five years."),
            ("energy_b.txt", "Grid-scale battery storage stabilizes the grid during peak evening load."),
        ],
        start=1,
    ):
        parent = ParentChunk(
            parent_id=f"d{idx}:p1",
            doc_id=f"d{idx}",
            filename=fname,
            text=f"FULL CONTEXT: {txt} Additional supporting background for synthesis.",
            page_start=1,
            page_end=1,
            section_title="Summary",
        )
        child = ChildChunk(
            chunk_id=f"d{idx}:p1:c1",
            parent_id=parent.parent_id,
            doc_id=f"d{idx}",
            filename=fname,
            text=txt,
            search_text=f"[Document: {fname} | Page: 1]\n{txt}",
            page=1,
            paragraph=1,
            section_title="Summary",
        )
        record = DocumentRecord(
            doc_id=f"d{idx}",
            filename=fname,
            file_hash=f"h{idx}",
            file_type="txt",
            size_bytes=len(txt),
            num_pages=1,
            num_parents=1,
            num_chunks=1,
        )
        embedder = FakeEmbedder()
        store.add_document(record, [parent], [child], embedder.embed_documents([child.search_text]))
    return store


def test_smart_pipeline_end_to_end_and_strips_hallucinated_filename() -> None:
    cfg = Settings(google_api_key="test-key", persist_store=False, enable_hyde=True)
    store = _seed_store()
    pipeline = SmartQueryPipeline(settings=cfg, store=store, embedder=FakeEmbedder(), llm=FakeLLM())

    resp = pipeline.run("How do solar cost trends relate to grid batteries?", options=QueryOptions(use_hyde=True))
    assert resp.abstention is False
    assert resp.grounding_score == 0.95
    assert len(resp.individual_answers) == 2
    assert len(resp.synthesized_themes) == 1
    # Hallucinated filename must be stripped!
    assert "hallucinated.pdf" not in resp.synthesized_themes[0].supporting_documents
    assert "energy_a.txt" in resp.synthesized_themes[0].supporting_documents
    assert resp.pipeline_trace.hyde_used is True
    assert resp.pipeline_trace.parent_expansion_used is True
    assert resp.pipeline_trace.grounding_checked is True


def test_crag_retries_when_initial_relevance_is_weak() -> None:
    cfg = Settings(google_api_key="test-key", persist_store=False, min_relevance_score=0.35)
    store = _seed_store()
    llm = FakeLLM(crag_first_low=True)
    pipeline = SmartQueryPipeline(settings=cfg, store=store, embedder=FakeEmbedder(), llm=llm)

    resp = pipeline.run("solar battery pricing")
    assert resp.pipeline_trace.crag_retried is True
    assert resp.pipeline_trace.crag_status == "correct"
    assert llm.rerank_calls >= 2


def test_empty_store_abstains_honestly() -> None:
    cfg = Settings(google_api_key="test-key", persist_store=False)
    pipeline = SmartQueryPipeline(
        settings=cfg,
        store=HybridVectorStore(persist=False),
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
    )
    resp = pipeline.run("Anything in the docs?")
    assert resp.abstention is True
    assert "No documents are indexed" in resp.answer


def test_lost_in_the_middle_reordering() -> None:
    store = _seed_store()
    chunks, _ = store.hybrid_rrf_search(
        queries=["solar", "battery"],
        query_embeddings=FakeEmbedder().embed_documents(["solar", "battery"]),
    )
    # Duplicate to 4 items with synthetic distinct ids for ordering check.
    four = chunks + chunks
    reordered = reorder_lost_in_middle(four)
    assert reordered[0] is four[0]
    assert reordered[-1] is four[1]
