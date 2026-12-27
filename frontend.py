from __future__ import annotations

import html
import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    layout="wide",
    page_title="Document Analysis & Theme Synthesis — Smart RAG",
    page_icon="📚",
)

# Read backend URL from environment so local dev works out of the box.
DEFAULT_API_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = int(os.getenv("BACKEND_TIMEOUT_SECONDS", "120"))


def load_css(file_path: str) -> None:
    try:
        with open(file_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass


def api_get(api_url: str, path: str) -> dict[str, Any]:
    resp = requests.get(f"{api_url}{path}", timeout=15)
    resp.raise_for_status()
    return resp.json()


def api_delete(api_url: str, path: str) -> dict[str, Any]:
    resp = requests.delete(f"{api_url}{path}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_documents(api_url: str) -> list[dict[str, Any]]:
    try:
        data = api_get(api_url, "/documents")
        return data.get("documents", [])
    except requests.exceptions.RequestException:
        return []


def render_pipeline_trace(trace: dict[str, Any], grounding_score: float) -> None:
    if not trace:
        return
    with st.expander("RAG Pipeline Trace", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Intent", trace.get("intent", "—"))
        c2.metric("Mode", trace.get("retrieval_mode", "hybrid").upper())
        c3.metric("CRAG Grade", trace.get("crag_status", "not_run").upper())
        c4.metric("Grounding", f"{grounding_score:.0%}")

        st.caption(
            f"Dense hits: {trace.get('candidates_dense', 0)} · "
            f"BM25 hits: {trace.get('candidates_sparse', 0)} · "
            f"Fused (RRF): {trace.get('candidates_fused', 0)} · "
            f"Selected: {trace.get('candidates_reranked', 0)} · "
            f"Reranker: `{trace.get('reranker_backend', 'none')}` · "
            f"Total latency: {trace.get('total_latency_ms', 0):.0f} ms"
        )

        rewritten = trace.get("rewritten_query")
        if rewritten:
            st.markdown(f"**Standalone Query:** {rewritten}")
        expanded = trace.get("expanded_queries") or []
        if expanded:
            st.markdown("**Expanded Queries:** " + " · ".join(f"`{q}`" for q in expanded))
        if trace.get("hyde_used") and trace.get("hyde_preview"):
            st.markdown(f"**HyDE Preview:** _{trace['hyde_preview']}_")
        if trace.get("crag_retried"):
            st.info("CRAG detected weak initial recall and automatically retried with broadened queries.")

        flags = []
        if trace.get("parent_expansion_used"):
            flags.append("Parent-Child expansion")
        if trace.get("lost_in_middle_reordered"):
            flags.append("Lost-in-the-Middle reorder")
        if trace.get("grounding_checked"):
            flags.append("Self-RAG grounding check")
        if flags:
            st.caption("Active optimizations: " + ", ".join(flags))

        unsupported = trace.get("unsupported_claims") or []
        if unsupported:
            st.warning("Potential unsupported claims flagged:\n- " + "\n- ".join(unsupported))

        latencies = trace.get("latency_ms") or {}
        if latencies:
            st.json(latencies)


def display_results(results_data: dict[str, Any]) -> None:
    """Safely render synthesized answer, themes, grounded answers, quotes, and trace."""
    executive = (results_data.get("answer") or "").strip()
    abstention = bool(results_data.get("abstention", False))
    grounding_score = float(results_data.get("grounding_score", 1.0))

    if executive:
        if abstention:
            st.warning(executive)
        else:
            st.subheader("Synthesized Answer")
            st.markdown(executive)

    themes = results_data.get("synthesized_themes") or []
    if themes:
        st.subheader("Cross-Document Themes")
        for i, theme in enumerate(themes, start=1):
            title = html.escape(str(theme.get("Theme", "Unnamed Theme")))
            doc_ids = html.escape(str(theme.get("Supporting Documents", "N/A")))
            highlight = html.escape(str(theme.get("Highlight", "No summary available.")))
            confidence = html.escape(str(theme.get("Confidence", "medium")).upper())
            st.markdown(
                f"""
                <div class="theme-card">
                    <div class="theme-header">
                        <span class="theme-title">Theme {i} &ndash; {title}</span>
                        <span class="theme-badge">{confidence}</span>
                    </div>
                    <div class="theme-docs">Sources: {doc_ids}</div>
                    <div class="theme-body">{highlight}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    elif not abstention:
        st.info("No distinct cross-document themes were identified for this query.")

    individual_answers = results_data.get("individual_answers") or []
    if individual_answers:
        st.markdown("---")
        st.subheader("Evidence & Individual Document Answers")
        rows = []
        for item in individual_answers:
            rows.append(
                {
                    "Document ID": item.get("Document ID", "N/A"),
                    "Extracted Answer": item.get("Extracted Answer", ""),
                    "Citation": item.get("Citation", "N/A"),
                    "Relevance": item.get("Relevance Score", 0.0),
                    "Grounded": "Yes" if item.get("Grounded", True) else "Check",
                    "Source Quote": item.get("Source Text", ""),
                }
            )
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        with st.expander("View Verbatim Source Quotes", expanded=False):
            for row in rows:
                st.markdown(f"**{row['Document ID']}** ({row['Citation']}) · Relevance `{row['Relevance']}`")
                if row["Source Quote"]:
                    st.markdown(f"> {row['Source Quote']}")
                else:
                    st.caption("No excerpt captured.")

    render_pipeline_trace(results_data.get("pipeline_trace") or {}, grounding_score)


# ----------------------------------------------------------------------
# Session State Initialization
# ----------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API_URL

load_css("style.css")

# ----------------------------------------------------------------------
# Sidebar: Connection & Smart RAG Controls
# ----------------------------------------------------------------------
with st.sidebar:
    st.title("RAG Controls")
    api_url = st.text_input("Backend API URL", value=st.session_state.api_url).rstrip("/")
    st.session_state.api_url = api_url

    health_data: dict[str, Any] | None = None
    try:
        health_data = api_get(api_url, "/health")
        if health_data.get("status") == "ok":
            st.success(f"Backend online · v{health_data.get('version', '?')}")
        else:
            st.warning("Backend running, but GOOGLE_API_KEY is missing.")
        st.caption(
            f"LLM: `{health_data.get('llm_model')}`\n\n"
            f"Embed: `{health_data.get('embedding_model')}` ({health_data.get('embedding_dimension')}d)\n\n"
            f"OCR: {'Available' if health_data.get('ocr_available') else 'Not installed'} · "
            f"Persist: {'On' if health_data.get('persist_store') else 'Off'}"
        )
    except requests.exceptions.RequestException:
        st.error("Backend unreachable. Start FastAPI first.")

    st.markdown("---")
    st.subheader("Retrieval Settings")
    retrieval_mode = st.selectbox(
        "Retrieval Mode",
        options=["hybrid", "dense", "sparse"],
        index=0,
        help="Hybrid combines FAISS vector search + BM25 keyword search using Reciprocal Rank Fusion (RRF).",
    )
    top_k = st.slider("Top Context Chunks", min_value=2, max_value=12, value=6)
    use_query_rewrite = st.checkbox("Query Rewriting (History-aware)", value=True)
    use_multi_query = st.checkbox("Multi-Query Expansion", value=True)
    use_hyde = st.checkbox("HyDE (Hypothetical Doc Embedding)", value=False)
    use_reranking = st.checkbox("Relevance Reranking", value=True)
    use_crag = st.checkbox("CRAG Adaptive Retry", value=True)
    use_parent_expansion = st.checkbox("Parent-Child Expansion", value=True)
    use_grounding_check = st.checkbox("Self-RAG Grounding Audit", value=True)

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------------
# Main Layout
# ----------------------------------------------------------------------
st.markdown("## Document Analysis & Theme Synthesis Chatbot")
st.caption("Powered by Hybrid Search (FAISS + BM25 + RRF), Hierarchical Parent-Child Chunking, Reranking, CRAG & Self-RAG.")

chat_col, knowledge_col = st.columns([2.2, 1])

with knowledge_col:
    st.subheader("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload documents",
        accept_multiple_files=True,
        type=["pdf", "txt", "md", "docx", "png", "jpg", "jpeg", "tiff", "bmp", "webp"],
        label_visibility="collapsed",
    )

    if st.button("Process & Index Documents", use_container_width=True, type="primary"):
        if uploaded_files:
            with st.spinner("Parsing, chunking, and indexing documents..."):
                files_for_api = [
                    ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                    for f in uploaded_files
                ]
                try:
                    response = requests.post(
                        f"{api_url}/upload/",
                        files=files_for_api,
                        timeout=REQUEST_TIMEOUT,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    if payload.get("indexed_count", 0) > 0:
                        st.success(payload.get("message", "Indexed successfully!"))
                    else:
                        st.warning(payload.get("message", "No new documents indexed."))
                    for res in payload.get("results", []):
                        badge = {"indexed": "OK", "duplicate": "DUP", "skipped": "SKIP", "error": "ERR"}.get(
                            res.get("status", ""), ""
                        )
                        st.caption(f"[{badge}] {res.get('filename')}: {res.get('message')}")
                except requests.exceptions.RequestException as exc:
                    st.error(f"Upload failed: {exc}")
        else:
            st.warning("Please choose one or more documents first.")

    st.markdown("---")
    docs = fetch_documents(api_url)
    st.write(f"**Indexed Documents ({len(docs)})**")

    selected_filter_ids: list[str] = []
    if docs:
        doc_label_map = {f"{d['filename']} ({d['num_chunks']} chunks)": d["doc_id"] for d in docs}
        chosen_labels = st.multiselect(
            "Filter query to specific docs (optional)",
            options=list(doc_label_map.keys()),
            default=[],
        )
        selected_filter_ids = [doc_label_map[lbl] for lbl in chosen_labels]

        for doc in docs:
            row_left, row_right = st.columns([4, 1])
            with row_left:
                st.info(
                    f"**{doc['filename']}**\n\n"
                    f"{doc['file_type'].upper()} · {doc['num_pages']} pg/sec · {doc['num_chunks']} chunks"
                )
            with row_right:
                if st.button("Del", key=f"del_{doc['doc_id']}", help=f"Remove {doc['filename']}"):
                    try:
                        api_delete(api_url, f"/documents/{doc['doc_id']}")
                        st.rerun()
                    except requests.exceptions.RequestException as exc:
                        st.error(f"Delete failed: {exc}")

        if st.button("Clear Knowledge Base", use_container_width=True):
            try:
                api_delete(api_url, "/documents")
                st.success("Knowledge base cleared.")
                st.rerun()
            except requests.exceptions.RequestException as exc:
                st.error(f"Clear failed: {exc}")
    else:
        st.info("No documents indexed yet. Upload files above to begin.")

with chat_col:
    st.subheader("Research Assistant")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                display_results(message["content"])
            else:
                st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question or request themes across your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Build compact text-only chat history for follow-up query rewriting.
        history_payload = []
        for msg in st.session_state.messages[:-1][-6:]:
            if msg["role"] == "user":
                history_payload.append({"role": "user", "content": str(msg["content"])})
            elif msg["role"] == "assistant" and isinstance(msg["content"], dict):
                summary = msg["content"].get("answer", "")
                if summary:
                    history_payload.append({"role": "assistant", "content": summary[:600]})

        request_body = {
            "question": prompt,
            "chat_history": history_payload,
            "options": {
                "retrieval_mode": retrieval_mode,
                "top_k": top_k,
                "use_query_rewrite": use_query_rewrite,
                "use_multi_query": use_multi_query,
                "use_hyde": use_hyde,
                "use_reranking": use_reranking,
                "use_crag": use_crag,
                "use_parent_expansion": use_parent_expansion,
                "use_grounding_check": use_grounding_check,
                "document_filter": selected_filter_ids or None,
            },
        }

        with st.chat_message("assistant"):
            with st.spinner("Running Smart RAG pipeline..."):
                try:
                    response = requests.post(
                        f"{api_url}/query/",
                        json=request_body,
                        timeout=REQUEST_TIMEOUT,
                    )
                    response.raise_for_status()
                    results = response.json()
                    st.session_state.messages.append({"role": "assistant", "content": results})
                    display_results(results)
                except requests.exceptions.HTTPError as exc:
                    detail = exc.response.text if exc.response is not None else str(exc)
                    st.error(f"Backend error: {detail}")
                except requests.exceptions.RequestException as exc:
                    st.error(f"Error connecting to backend ({api_url}): {exc}")
