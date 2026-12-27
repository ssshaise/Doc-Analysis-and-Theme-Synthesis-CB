from __future__ import annotations

import json
import logging
import math
import re
import threading
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from ..models.domain import ChildChunk, DocumentRecord, ParentChunk, RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize preserving acronyms, numbers, product codes, and identifiers."""
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(text) if len(tok) > 1 or tok.isdigit()]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class HybridVectorStore:
    """
    Thread-safe, disk-persistent hybrid retrieval store combining:
    - Dense semantic search via FAISS IndexFlatIP (cosine similarity on L2-normalized vectors)
    - Sparse lexical search via BM25Okapi
    - Reciprocal Rank Fusion (RRF) across retrievers & expanded queries
    - MMR diversity & per-document cap for cross-document theme synthesis
    - Parent-Child context lookup
    """

    def __init__(
        self,
        store_dir: Optional[Path] = None,
        persist: bool = True,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self._lock = threading.RLock()
        self.store_dir = Path(store_dir) if store_dir else None
        self.persist = persist and self.store_dir is not None
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

        self._documents: dict[str, DocumentRecord] = {}
        self._parents: dict[str, ParentChunk] = {}
        self._chunks: list[ChildChunk] = []
        self._embeddings: Optional[np.ndarray] = None
        self._faiss_index: Optional[faiss.IndexFlatIP] = None
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_corpus: list[list[str]] = []

        if self.persist:
            self._load()

    # ------------------------------------------------------------------
    # Properties & Introspection
    # ------------------------------------------------------------------
    @property
    def total_documents(self) -> int:
        with self._lock:
            return len(self._documents)

    @property
    def total_chunks(self) -> int:
        with self._lock:
            return len(self._chunks)

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            return sorted(self._documents.values(), key=lambda d: d.uploaded_at, reverse=True)

    def has_file_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        with self._lock:
            for doc in self._documents.values():
                if doc.file_hash == file_hash:
                    return doc
            return None

    def get_parent_text(self, parent_id: str) -> str:
        with self._lock:
            parent = self._parents.get(parent_id)
            return parent.text if parent else ""

    # ------------------------------------------------------------------
    # Index Rebuild & Persistence
    # ------------------------------------------------------------------
    def _rebuild_indices_unlocked(self) -> None:
        if not self._chunks:
            self._faiss_index = None
            self._bm25 = None
            self._bm25_corpus = []
            self._embeddings = None
            return

        if self._embeddings is not None and len(self._embeddings) == len(self._chunks):
            dim = self._embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(self._embeddings)
            self._faiss_index = index
        else:
            self._faiss_index = None

        self._bm25_corpus = [tokenize_for_bm25(c.search_text) for c in self._chunks]
        # Avoid empty-vocabulary crash when chunks contain only punctuation.
        if any(self._bm25_corpus):
            bm25 = BM25Okapi(self._bm25_corpus)
            # Use Lucene's strictly-positive IDF: log(1 + (N - df + 0.5) / (df + 0.5)).
            # Prevents classic BM25Okapi IDF collapsing to 0 or negative on small 1-2 doc corpora.
            n_docs = len(self._bm25_corpus)
            df_counts: dict[str, int] = {}
            for doc_tokens in self._bm25_corpus:
                for term in set(doc_tokens):
                    df_counts[term] = df_counts.get(term, 0) + 1
            for term, freq in df_counts.items():
                bm25.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            self._bm25 = bm25
        else:
            self._bm25 = None

    def _save_unlocked(self) -> None:
        if not self.persist or self.store_dir is None:
            return
        self.store_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.store_dir / "metadata.json"
        emb_path = self.store_dir / "embeddings.npy"
        faiss_path = self.store_dir / "index.faiss"

        payload = {
            "documents": [d.to_dict() for d in self._documents.values()],
            "parents": [p.to_dict() for p in self._parents.values()],
            "chunks": [c.to_dict() for c in self._chunks],
        }
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_meta.replace(meta_path)

        if self._embeddings is not None and len(self._embeddings) > 0:
            np.save(str(emb_path), self._embeddings)
        elif emb_path.exists():
            emb_path.unlink()

        if self._faiss_index is not None:
            faiss.write_index(self._faiss_index, str(faiss_path))
        elif faiss_path.exists():
            faiss_path.unlink()

    def _load(self) -> None:
        if self.store_dir is None:
            return
        meta_path = self.store_dir / "metadata.json"
        emb_path = self.store_dir / "embeddings.npy"
        if not meta_path.is_file():
            return
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            self._documents = {
                d["doc_id"]: DocumentRecord.from_dict(d) for d in data.get("documents", [])
            }
            self._parents = {
                p["parent_id"]: ParentChunk.from_dict(p) for p in data.get("parents", [])
            }
            self._chunks = [ChildChunk.from_dict(c) for c in data.get("chunks", [])]
            if emb_path.is_file() and self._chunks:
                loaded = np.load(str(emb_path)).astype(np.float32)
                if len(loaded) == len(self._chunks):
                    self._embeddings = _l2_normalize(loaded)
                else:
                    logger.warning("Stored embeddings count mismatch; dense index disabled until re-ingest.")
            self._rebuild_indices_unlocked()
            logger.info(
                "Loaded persistent store: %d documents, %d chunks.",
                len(self._documents),
                len(self._chunks),
            )
        except Exception as exc:
            logger.warning("Failed to load persistent store from %s: %s", self.store_dir, exc)

    # ------------------------------------------------------------------
    # Mutations (Incremental Add / Delete / Clear)
    # ------------------------------------------------------------------
    def add_document(
        self,
        record: DocumentRecord,
        parents: list[ParentChunk],
        chunks: list[ChildChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunk count ({len(chunks)}) does not match embeddings ({len(embeddings)}).")
        if not chunks:
            raise ValueError("Cannot index a document with zero chunks.")

        new_vectors = _l2_normalize(np.asarray(embeddings, dtype=np.float32))

        with self._lock:
            if self._embeddings is not None and self._embeddings.shape[1] != new_vectors.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: existing store has {self._embeddings.shape[1]} dims, "
                    f"new vectors have {new_vectors.shape[1]} dims. Clear the store or match EMBEDDING_DIMENSION."
                )

            self._documents[record.doc_id] = record
            for parent in parents:
                self._parents[parent.parent_id] = parent
            self._chunks.extend(chunks)

            if self._embeddings is None:
                self._embeddings = new_vectors
            else:
                self._embeddings = np.vstack([self._embeddings, new_vectors])

            self._rebuild_indices_unlocked()
            self._save_unlocked()

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._documents:
                return False
            keep_indices = [i for i, chunk in enumerate(self._chunks) if chunk.doc_id != doc_id]
            del self._documents[doc_id]
            self._parents = {
                pid: parent for pid, parent in self._parents.items() if parent.doc_id != doc_id
            }
            self._chunks = [self._chunks[i] for i in keep_indices]
            if self._embeddings is not None:
                self._embeddings = (
                    self._embeddings[keep_indices] if keep_indices else None
                )
            self._rebuild_indices_unlocked()
            self._save_unlocked()
            return True

    def clear(self) -> None:
        with self._lock:
            self._documents.clear()
            self._parents.clear()
            self._chunks.clear()
            self._embeddings = None
            self._faiss_index = None
            self._bm25 = None
            self._bm25_corpus = []
            self._save_unlocked()

    # ------------------------------------------------------------------
    # Retrieval Helpers
    # ------------------------------------------------------------------
    def _allowed_indices(self, document_filter: Optional[list[str]]) -> Optional[set[int]]:
        if not document_filter:
            return None
        filter_set = {f.strip().lower() for f in document_filter if f and f.strip()}
        if not filter_set:
            return None
        allowed = {
            i
            for i, chunk in enumerate(self._chunks)
            if chunk.doc_id.lower() in filter_set or chunk.filename.lower() in filter_set
        }
        return allowed

    def dense_search(
        self,
        query_embedding: list[float],
        top_k: int = 12,
        document_filter: Optional[list[str]] = None,
    ) -> list[tuple[int, float]]:
        with self._lock:
            if self._faiss_index is None or not self._chunks:
                return []
            q_vec = _l2_normalize(np.asarray([query_embedding], dtype=np.float32))
            if q_vec.shape[1] != self._faiss_index.d:
                raise ValueError(
                    f"Query embedding dim ({q_vec.shape[1]}) != index dim ({self._faiss_index.d})."
                )
            allowed = self._allowed_indices(document_filter)
            if allowed is not None and not allowed:
                return []

            search_k = len(self._chunks) if allowed is not None else min(top_k, len(self._chunks))
            scores, indices = self._faiss_index.search(q_vec, search_k)
            results: list[tuple[int, float]] = []
            for idx, score in zip(indices[0], scores[0]):
                if idx < 0:
                    continue
                if allowed is not None and int(idx) not in allowed:
                    continue
                results.append((int(idx), float(score)))
                if len(results) >= top_k:
                    break
            return results

    def sparse_search(
        self,
        query: str,
        top_k: int = 12,
        document_filter: Optional[list[str]] = None,
    ) -> list[tuple[int, float]]:
        with self._lock:
            if self._bm25 is None or not self._chunks:
                return []
            tokens = tokenize_for_bm25(query)
            if not tokens:
                return []
            allowed = self._allowed_indices(document_filter)
            if allowed is not None and not allowed:
                return []

            raw_scores = self._bm25.get_scores(tokens)
            ranked = sorted(
                (
                    (idx, float(score))
                    for idx, score in enumerate(raw_scores)
                    if score > 0 and (allowed is None or idx in allowed)
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            return ranked[:top_k]

    def hybrid_rrf_search(
        self,
        queries: list[str],
        query_embeddings: list[list[float]],
        sparse_queries: Optional[list[str]] = None,
        retrieval_mode: str = "hybrid",
        dense_top_k: int = 12,
        sparse_top_k: int = 12,
        document_filter: Optional[list[str]] = None,
        max_candidates: int = 20,
        max_per_doc: Optional[int] = None,
        mmr_lambda: float = 0.7,
    ) -> tuple[list[RetrievedChunk], dict[str, int]]:
        """
        Run dense and/or sparse retrieval across one or more queries and combine
        with Reciprocal Rank Fusion (RRF), followed by optional MMR diversity selection.
        """
        with self._lock:
            stats = {"dense_hits": 0, "sparse_hits": 0, "fused_hits": 0}
            if not self._chunks:
                return [], stats

            rrf_scores: dict[int, float] = {}
            dense_scores: dict[int, float] = {}
            sparse_scores: dict[int, float] = {}
            matched_by: dict[int, list[str]] = {}

            def _record_ranking(ranked_list: list[tuple[int, float]], weight: float, query_text: str, is_dense: bool) -> None:
                for rank, (idx, score) in enumerate(ranked_list, start=1):
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (weight / (self.rrf_k + rank))
                    if is_dense:
                        dense_scores[idx] = max(dense_scores.get(idx, float("-inf")), score)
                    else:
                        sparse_scores[idx] = max(sparse_scores.get(idx, 0.0), score)
                    q_list = matched_by.setdefault(idx, [])
                    if query_text not in q_list:
                        q_list.append(query_text)

            use_dense = retrieval_mode in ("hybrid", "dense")
            use_sparse = retrieval_mode in ("hybrid", "sparse")

            if use_dense:
                for q_text, q_emb in zip(queries, query_embeddings):
                    hits = self.dense_search(q_emb, top_k=dense_top_k, document_filter=document_filter)
                    stats["dense_hits"] += len(hits)
                    _record_ranking(hits, self.dense_weight, q_text, is_dense=True)

            if use_sparse:
                lexical_list = sparse_queries if sparse_queries is not None else queries
                for q_text in lexical_list:
                    hits = self.sparse_search(q_text, top_k=sparse_top_k, document_filter=document_filter)
                    stats["sparse_hits"] += len(hits)
                    _record_ranking(hits, self.sparse_weight, q_text, is_dense=False)

            if not rrf_scores:
                return [], stats

            stats["fused_hits"] = len(rrf_scores)
            ordered_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

            # Optional MMR diversity re-ordering using stored embeddings when available.
            if (
                use_dense
                and self._embeddings is not None
                and len(ordered_indices) > 2
                and 0.0 < mmr_lambda < 1.0
            ):
                ordered_indices = self._mmr_select(
                    candidate_indices=ordered_indices,
                    base_scores=rrf_scores,
                    limit=max_candidates,
                    mmr_lambda=mmr_lambda,
                    max_per_doc=max_per_doc,
                )
            else:
                ordered_indices = self._cap_per_doc(ordered_indices, max_per_doc, max_candidates)

            results: list[RetrievedChunk] = []
            for idx in ordered_indices:
                chunk = self._chunks[idx]
                parent = self._parents.get(chunk.parent_id)
                results.append(
                    RetrievedChunk(
                        chunk=chunk,
                        parent_text=parent.text if parent else "",
                        dense_score=max(0.0, dense_scores.get(idx, 0.0)),
                        sparse_score=sparse_scores.get(idx, 0.0),
                        rrf_score=rrf_scores[idx],
                        final_score=rrf_scores[idx],
                        matched_queries=matched_by.get(idx, []),
                    )
                )
            return results, stats

    def _cap_per_doc(
        self,
        indices: list[int],
        max_per_doc: Optional[int],
        limit: int,
    ) -> list[int]:
        if max_per_doc is None:
            return indices[:limit]
        selected: list[int] = []
        counts: dict[str, int] = {}
        overflow: list[int] = []
        for idx in indices:
            doc_id = self._chunks[idx].doc_id
            if counts.get(doc_id, 0) < max_per_doc:
                selected.append(idx)
                counts[doc_id] = counts.get(doc_id, 0) + 1
                if len(selected) >= limit:
                    return selected
            else:
                overflow.append(idx)
        for idx in overflow:
            if len(selected) >= limit:
                break
            selected.append(idx)
        return selected

    def _mmr_select(
        self,
        candidate_indices: list[int],
        base_scores: dict[int, float],
        limit: int,
        mmr_lambda: float,
        max_per_doc: Optional[int],
    ) -> list[int]:
        """Select diverse candidates balancing fusion relevance against embedding similarity."""
        if self._embeddings is None:
            return self._cap_per_doc(candidate_indices, max_per_doc, limit)

        pool = list(candidate_indices[: max(limit * 3, 24)])
        max_base = max(base_scores[i] for i in pool) or 1.0
        selected: list[int] = []
        doc_counts: dict[str, int] = {}

        while pool and len(selected) < limit:
            best_idx = None
            best_score = float("-inf")
            for idx in pool:
                doc_id = self._chunks[idx].doc_id
                if max_per_doc is not None and doc_counts.get(doc_id, 0) >= max_per_doc:
                    continue
                relevance = base_scores[idx] / max_base
                if not selected:
                    diversity_penalty = 0.0
                else:
                    sims = self._embeddings[selected] @ self._embeddings[idx]
                    diversity_penalty = float(np.max(sims))
                mmr_score = mmr_lambda * relevance - (1.0 - mmr_lambda) * diversity_penalty
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            if best_idx is None:
                # Relax per-doc cap only if fewer than limit candidates remain.
                max_per_doc = None
                continue
            selected.append(best_idx)
            doc_id = self._chunks[best_idx].doc_id
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            pool.remove(best_idx)

        return selected
