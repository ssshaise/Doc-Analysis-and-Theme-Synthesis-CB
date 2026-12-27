from __future__ import annotations

from backend.app.core.models.domain import ParsedSection
from backend.app.core.services.chunker import HierarchicalChunker, split_semantic_recursive


def test_split_semantic_recursive_respects_size_and_overlap() -> None:
    text = " ".join(f"Sentence number {i} contains useful research findings." for i in range(1, 30))
    chunks = split_semantic_recursive(text, chunk_size=220, chunk_overlap=50)
    assert len(chunks) > 3
    for chunk in chunks:
        assert len(chunk) <= 220
    # Verify adjacent chunks share overlap text.
    assert any(word in chunks[1] for word in chunks[0].split()[-5:])


def test_hierarchical_chunker_creates_linked_parent_child_with_headers() -> None:
    body = " ".join(f"Paragraph detail {i} describes policy outcomes." for i in range(1, 45))
    section = ParsedSection(text=body, page=2, section_title="Policy Impact", content_type="text")
    chunker = HierarchicalChunker(
        parent_chunk_size=900,
        parent_chunk_overlap=100,
        child_chunk_size=260,
        child_chunk_overlap=50,
    )

    parents, children = chunker.chunk_sections(doc_id="doc123", filename="policy.pdf", sections=[section])
    assert len(parents) >= 2
    assert len(children) > len(parents)

    parent_ids = {p.parent_id for p in parents}
    for child in children:
        assert child.parent_id in parent_ids
        assert "Document: policy.pdf" in child.search_text
        assert "Page: 2" in child.search_text
        assert "Section: Policy Impact" in child.search_text
        assert child.page == 2


def test_contextual_enrichment_calls_llm_when_enabled() -> None:
    class StubLLM:
        def generate_text(self, prompt: str, system_instruction=None, temperature=None) -> str:
            return "This excerpt summarizes Q4 revenue performance in the annual report."

        def generate_structured(self, prompt, schema, system_instruction=None, temperature=None):
            raise NotImplementedError

    long_text = " ".join(f"Fact {i}: revenue grew steadily across Europe." for i in range(1, 25))
    section = ParsedSection(text=long_text, page=1, section_title="Financials")
    chunker = HierarchicalChunker(
        parent_chunk_size=1200,
        child_chunk_size=250,
        child_chunk_overlap=40,
        enable_contextual_enrichment=True,
        llm=StubLLM(),
    )

    _, children = chunker.chunk_sections("d1", "report.pdf", [section])
    assert len(children) > 1
    assert all("Q4 revenue performance" in c.context_prefix for c in children)
    assert all("Q4 revenue performance" in c.search_text for c in children)
