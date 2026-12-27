# Document Analysis & Theme Synthesis Chatbot — Smart RAG v2.0

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![Gemini](https://img.shields.io/badge/Google-Gemini_GenAI-4285F4?style=for-the-badge)

A multi-document research assistant upgraded from a naive prototype RAG pipeline to a **modern modular Smart RAG** system inspired by Kiran V Holla's [Advanced RAG: Techniques & Concepts](https://medium.com/data-science-collective/advanced-rag-techniques-concepts-e0b67366c5cf).

For a complete audit of every bug/hole fixed and a detailed before/after comparison, see [COMPARISON.md](COMPARISON.md).

---

## Key Features

- **Format-Aware Ingestion:** `.pdf` (via `pdfplumber` with table-to-Markdown extraction + `pypdf` fallback), `.txt`, `.md` (heading-aware), `.docx` (headings + tables), and images via cross-platform Tesseract OCR.
- **Persistent Incremental Knowledge Base:** Add documents without wiping prior ones, deduplicate via SHA-256 content hashes, filter queries to selected documents, and delete individual documents or clear the store. Persists to `backend/data/store/`.
- **Hierarchical Parent-Child + Contextual Chunking:** Indexes fine-grained child chunks with contextual headers (`Document | Page | Section`, plus optional LLM-generated contextual blurbs) and expands winning hits to larger parent sections during synthesis.
- **Hybrid Retrieval + RRF + MMR:** Combines dense cosine similarity (**FAISS**) with sparse lexical matching (**BM25Okapi**) via **Reciprocal Rank Fusion (RRF)** and **Maximal Marginal Relevance (MMR)** diversity caps so themes span multiple documents.
- **Adaptive Query Intelligence:** Intent classification, conversation-aware query rewriting for follow-ups, multi-query expansion, and optional **HyDE** (Hypothetical Document Embeddings).
- **Reranking & CRAG Self-Correction:** Two-tier reranking (optional local Cross-Encoder or built-in Gemini batch structured reranker) plus **CRAG-style grading** that automatically retries with broadened queries when initial recall is weak.
- **Lost-in-the-Middle Mitigation & Self-RAG Grounding:** Reorders top chunks to the start and end of the context window, generates executive answers + verbatim quotes + cross-document themes in a single **structured Pydantic** call, and runs a grounding audit to flag unsupported claims and abstain honestly when evidence is missing.
- **Full Pipeline Trace UI:** Inspect rewritten queries, expanded queries, dense/BM25/RRF counts, CRAG status, grounding score, verbatim source quotes, and per-stage latency directly in Streamlit.

---

## Architecture Overview

```text
Upload (.pdf, .txt, .md, .docx, images)
  -> Sanitize filename, validate size/count, SHA-256 dedup
  -> Format-aware Parser (pdfplumber/tables, pypdf, docx, md/txt, OCR)
  -> Hierarchical Parent-Child Chunker + Contextual Headers
  -> Gemini Embeddings (RETRIEVAL_DOCUMENT, Matryoshka dims)
  -> Persistent Hybrid Store (FAISS IndexFlatIP + BM25Okapi + JSON registry)

User Question (+ optional chat history & doc filter)
  -> Query Planning: intent + rewrite + multi-query + optional HyDE
  -> Hybrid Retrieval: FAISS dense + BM25 sparse -> RRF -> MMR diversity
  -> Reranking: local Cross-Encoder (optional) OR Gemini batch reranker
  -> CRAG Grading: Correct / Ambiguous / Incorrect (auto-retry if weak)
  -> Parent-Child Expansion + Lost-in-the-Middle Reordering
  -> Single Structured Synthesis: executive answer + evidence + themes
  -> Self-RAG Grounding Audit + verified filenames + abstain if insufficient
```

---

## Setup & Running Locally

### 1. Clone the repository
```bash
git clone https://github.com/ssshaise/Doc-Analysis-and-Theme-Synthesis-CB.git
cd Doc-Analysis-and-Theme-Synthesis-CB
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r backend/requirements.txt
pip install -r requirements.txt
```
*(Optional)* For local Cross-Encoder reranking:
```bash
pip install -r backend/requirements-rerank.txt
```
*(Optional)* For image OCR, install the Tesseract binary on your system (auto-detected from `PATH`, or set `TESSERACT_CMD` in `.env`).

### 3. Configure environment variables
Copy `.env.example` to `.env` (or `backend/.env`) and add your Gemini API key:
```bash
cp .env.example .env
```
Minimum required value:
```env
GOOGLE_API_KEY=your_actual_api_key_here
```
Model IDs (`LLM_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`) are fully configurable via `.env`.

### 4. Start Backend & Frontend
Terminal 1 (FastAPI backend on `http://localhost:8000`):
```bash
uvicorn backend.app.main:app --reload --port 8000
```
Terminal 2 (Streamlit frontend on `http://localhost:8501`):
```bash
streamlit run frontend.py
```
On Linux/macOS/WSL you can run both with:
```bash
bash start.sh
```

### 5. Run Tests
```bash
pytest -v
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Readiness status, active models, OCR/reranker availability, store counts |
| `POST` | `/upload/` | Incrementally parse, chunk, embed, and index uploaded documents |
| `GET` | `/documents` | List indexed documents and chunk counts |
| `DELETE` | `/documents/{doc_id}` | Remove a single document and rebuild indices |
| `DELETE` | `/documents` | Clear the entire knowledge base |
| `POST` | `/query/` | Run the Smart RAG pipeline with optional per-request feature toggles |

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.
