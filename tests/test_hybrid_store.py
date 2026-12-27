from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.models.domain import ChildChunk, DocumentRecord, ParentChunk
from backend.app.core.services.hybrid_store import HybridVectorStore


def _make_doc(doc_id: str, filename: str, file_hash: str, chunks_text: list[str]):
    parent = ParentChunk(
        parent_id=f"{doc_id}:p1",
        doc_id=doc_id,
        filename=filename,
        text=" ".join(chunks_text),
        page_start=1,
        page_end=1,
        section_title="Intro",
    )
    children = [
        ChildChunk(
            chunk_id=f"{doc_id}:p1:c{i}",
            parent_id=parent.parent_id,
            doc_id=doc_id,
            filename=filename,
            text=txt,
            search_text=f"[Document: {filename} | Page: 1]\n{txt}",
            page=1,
            paragraph=i + 1,
            section_title="Intro",
        )
        for i, txt in enumerate(chunks_text)
    ]
    record = DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        file_hash=file_hash,
        file_type="txt",
        size_bytes=123,
        num_pages=1,
        num_parents=1,
        num_chunks=len(children),
    )
    return record, [parent], children


def test_incremental_add_dedup_delete_and_persistence(tmp_path: Path) -> None:
    store = HybridVectorStore(store_dir=tmp_path / "store", persist=True)

    r1, p1, c1 = _make_doc("d1", "alpha.txt", "hash1", ["Quantum code ZX-991 improves cooling."])
    store.add_document(r1, p1, c1, [[1.0, 0.0, 0.0, 0.0]])

    # Second upload MUST append, not overwrite d1!
    r2, p2, c2 = _make_doc("d2", "beta.txt", "hash2", ["Climate policy targets net zero by 2040."])
    store.add_document(r2, p2, c2, [[0.0, 1.0, 0.0, 0.0]])

    assert store.total_documents == 2
    assert store.total_chunks == 2
    assert store.has_file_hash("hash1") is not None

    # Reload fresh instance from disk to verify persistence.
    reloaded = HybridVectorStore(store_dir=tmp_path / "store", persist=True)
    assert reloaded.total_documents == 2
    assert reloaded.total_chunks == 2

    # BM25 sparse search finds exact identifier ZX-991.
    sparse_hits = reloaded.sparse_search("ZX-991", top_k=2)
    assert sparse_hits
    assert sparse_hits[0][0] == 0

    # Document filter restricts results strictly to d2.
    filtered_hits, _ = reloaded.hybrid_rrf_search(
        queries=["cooling"],
        query_embeddings=[[1.0, 0.0, 0.0, 0.0]],
        retrieval_mode="hybrid",
        document_filter=["d2"],
    )
    assert all(h.chunk.doc_id == "d2" for h in filtered_hits)

    # Delete d1 and confirm d2 remains.
    assert reloaded.delete_document("d1") is True
    assert reloaded.total_documents == 1
    assert reloaded.list_documents()[0].doc_id == "d2"

    # Dimension mismatch rejected cleanly.
    r3, p3, c3 = _make_doc("d3", "gamma.txt", "hash3", ["Wrong embedding dim."])
    with pytest.raises(ValueError, match="dimension mismatch"):
        reloaded.add_document(r3, p3, c3, [[0.1, 0.2]])
