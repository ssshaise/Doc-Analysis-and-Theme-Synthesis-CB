# Project Audit & RAG Architecture Comparison

This document details:
1. Every **bug, mistake, security issue, and architectural hole** found in the original repository.
2. How the upgraded **v2.0 Smart RAG** architecture maps directly to modern RAG concepts from Kiran V Holla's *"Advanced RAG: Techniques & Concepts"* (Data Science Collective, Medium).
3. A side-by-side **Legacy (v1.0) vs. Modern Smart RAG (v2.0)** comparison table.

---

## Part 1: Bugs, Mistakes & Holes Found in Legacy v1.0

### A. Critical Functional Bugs
| # | Issue | Where It Was | Impact |
|---|---|---|---|
| 1 | **`.txt` advertised but silently ignored** | `frontend.py`, `README.md`, `documentprocessor.py` | Uploader & README promised `.txt`, yet backend only accepted `.pdf` and images—silently skipping `.txt` files. |
| 2 | **Uploading new files wiped the entire knowledge base** | `endpoints.py` (`db_store.vector_store = vector_store`) | Every `/upload/` overwrote previous documents while `frontend.py` appended filenames to `st.session_state`, deceiving users into thinking old files were still searchable. |
| 3 | **Retired / deprecated Google API models** | `documentprocessor.py`, `queryprocessor.py` | Hardcoded `models/embedding-001` (retired, returns `404 Not Found`) and `gemini-2.0-flash` (deprecated). |
| 4 | **Deprecated LangChain APIs & unpinned deps** | `queryprocessor.py`, `documentprocessor.py`, `requirements.txt` | Used removed/deprecated `LLMChain`, `langchain.schema`, and unpinned packages. |
| 5 | **Broken `.env` resolution & inconsistent API key passing** | `config.py`, `queryprocessor.py` | Hardcoded `env_path = 'backend/.env'` (broke when run from `backend/`). `QueryProcessor` omitted `google_api_key` and instantiated an unused duplicate `self.embeddings`. |
| 6 | **Hardcoded third-party Render URL** | `frontend.py` | Hardcoded `API_URL = "https://ruchir-srivastava-wasserstoff.onrender.com"`, ignoring local FastAPI backend advertised in `README.md`. |
| 7 | **Hardcoded Windows Tesseract path** | `documentprocessor.py` | `pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'` inside `try/except` never raises on Linux/macOS, breaking OCR in containers/cloud. |
| 8 | **Fragile regex parsing of themes** | `queryprocessor.py` | `split("Theme Name:")` + regex silently dropped all themes whenever Gemini added markdown bolding (`**Theme Name:**`), bullets, or formatting variations. |
| 9 | **Unused deps & polluted requirements** | `backend/requirements.txt` | Included `streamlit`, `streamlit-lottie`, `requests`, `pandas`, and unused `pdfplumber` inside backend requirements. |
| 10 | **Typos, broken CSS, and stale README** | `frontend.py`, `main.py`, `style.css`, `README.md` | `"ReasearchGPT"`, `"Document Reasearch"`, invisible Unicode space hack in subheader, `ection[data-testid="stSidebar"]` (missing `s`), wrong GitHub clone URL. |

### B. Security & Reliability Holes
| # | Hole | Where It Was | Fix in v2.0 |
|---|---|---|---|
| 1 | **Path Traversal on Upload** | `file_path = os.path.join(temp_dir, file.filename)` | `sanitize_filename()` strips directory components + UUID prefix inside `tempfile.TemporaryDirectory()`. |
| 2 | **Stored XSS / HTML Injection** | `st.markdown(theme_html, unsafe_allow_html=True)` | All LLM-generated values passed through `html.escape()` before rendering styled cards. |
| 3 | **Shared Temp Directory Race Condition** | `backend/data/temp_files` | Isolated per-request `tempfile.TemporaryDirectory()`. |
| 4 | **No Thread Safety & Event-Loop Blocking** | `db_store.vector_store`, `async def` sync calls | `threading.RLock()` on `HybridVectorStore` + FastAPI `run_in_threadpool()` for all sync IO/CPU work. |
| 5 | **Swallowed HTTP Exceptions & Fake Errors** | `endpoints.py`, `queryprocessor.py` | Preserves 400/404/503 status codes; stops injecting `"Error processing this document."` strings into Theme Synthesis. |
| 6 | **Missing CORS, Timeouts, Upload Limits & Dedup** | `main.py`, `frontend.py`, `documentprocessor.py` | Added `CORSMiddleware`, HTTP timeouts, file size/count caps, question max length, and SHA-256 deduplication. |
| 7 | **Zero Tests, Zero Logging, Zero Persistence** | Entire repo | Added `pytest` suite (with injected mock providers), structured logging, `/health` readiness endpoint, and disk persistence. |

### C. Naive RAG Architecture Holes
1. **Fixed-size page splitting only**: `RecursiveCharacterTextSplitter(1000, 200)` broke semantics, lost headings/tables, and never preserved parent context.
2. **Dense-only retrieval (`k=5`, no score threshold)**: Failed on exact keywords, acronyms, legal clauses, product codes, and IDs; always returned 5 chunks even if completely irrelevant.
3. **No query transformation**: Raw user input hit FAISS directly—no follow-up pronoun resolution, no synonym/multi-query expansion, no HyDE.
4. **No reranking or diversity control**: All 5 retrieved chunks could come from one paragraph of one document, defeating cross-document theme synthesis.
5. **No corrective retrieval or grounding check**: No CRAG retry when recall was poor, no abstention when evidence was missing, no Self-RAG verification, and `frontend.py` literally dropped `"Source Text"` so users couldn't verify citations!
6. **Inefficient sequential generation**: 5 separate `LLMChain` calls with forced `time.sleep(1)` (5+ seconds wasted per query before even starting theme synthesis).

---

## Part 2: Side-by-Side Comparison (Legacy v1.0 vs. Modern Smart RAG v2.0)

| Dimension | Legacy v1.0 (Naive RAG) | Modern Smart RAG v2.0 | Concept from Advanced RAG Article |
|---|---|---|---|
| **Supported Formats** | PDF (`PyPDFLoader`), Images (Windows-only Tesseract). `.txt` silently dropped. | PDF (`pdfplumber` + table→Markdown + `pypdf` fallback), `.txt`, `.md` (heading-aware), `.docx` (headings + tables), Images (cross-platform Tesseract). | Format- & structure-aware ingestion |
| **Chunking Strategy** | Flat fixed-size (`1000 / 200`) per page | **Hierarchical Parent-Child** (`1600` parent / `480` child) with sentence/table-aware splits | Parent-Child / Hierarchical Chunking |
| **Chunk Enrichment** | Raw text only | Structured metadata header (`Document \| Page \| Section`) + optional LLM contextual blurb | Contextual Retrieval |
| **Embedding Model** | `models/embedding-001` (retired) | `gemini-embedding-001` (configurable) with `task_type` (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`) & MRL `output_dimensionality=768` | Asymmetric Retrieval Embeddings |
| **Retrieval Index** | In-memory FAISS only (wiped on restart & upload) | Persistent **Hybrid Index**: FAISS (`IndexFlatIP` cosine) + **BM25Okapi** sparse lexical index + JSON document registry | Hybrid Search (Dense + Sparse) |
| **Document Management** | Overwrite-all on every upload | Incremental add, SHA-256 dedup, list, filter-by-doc, delete single doc, clear all | Production Knowledge Base Lifecycle |
| **Query Understanding** | None (raw prompt sent to FAISS) | Intent classification (`factual`/`comparative`/`thematic`/`follow_up`), conversation-aware rewrite, **Multi-Query Expansion**, optional **HyDE** | Query Transformation & HyDE |
| **Fusion & Diversity** | None (raw top-5 L2 distance) | **Reciprocal Rank Fusion (RRF, k=60)** across retrievers × queries + **MMR** diversity + per-document cap | RRF & Diversity Selection |
| **Reranking** | None | Two-tier: optional local **Cross-Encoder** (`sentence-transformers`) or built-in **Gemini Batch Relevance Reranker** (0.0–1.0) | Post-Retrieval Reranking |
| **Self-Correction** | Blindly trusts top-5 chunks | **CRAG-style grading** (`correct` / `ambiguous` / `incorrect`) with automatic broadened-query retry + honest **abstention** | Corrective RAG (CRAG) |
| **Context Ordering** | Arbitrary retrieval order | **Parent-Child Expansion** + **Lost-in-the-Middle reordering** (strongest chunks at start & end) | Lost-in-the-Middle Mitigation |
| **Generation & Parsing** | 5× sequential `LLMChain` + `sleep(1)` + fragile regex | **Single structured Pydantic call** via native `google-genai` `response_schema` → executive answer, evidence table, verbatim quotes, cross-doc themes | Structured Output & Batched Synthesis |
| **Hallucination Control** | Prompt instruction only | **Self-RAG Grounding Audit**: verifies claims against source chunks, checks filenames against retrieved set, outputs `grounding_score` & flags unsupported claims | Self-RAG Verification |
| **UI & Observability** | XSS-prone HTML, no trace, hides source quotes | XSS-safe theme cards, verbatim quotes expander, per-stage **Pipeline Trace** (counts, latency ms, CRAG status, rewritten Qs), interactive RAG toggles | Explainable & Debuggable RAG |
| **SDK & Tests** | Deprecated LangChain `LLMChain`, 0 tests | Clean `google-genai` SDK + Protocol abstractions + full `pytest` unit & API integration suite | Modular RAG Architecture |
