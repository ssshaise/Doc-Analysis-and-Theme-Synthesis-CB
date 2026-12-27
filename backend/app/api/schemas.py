from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChatMessageInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class QueryOptions(BaseModel):
    """Per-request toggles allowing users to inspect or tune Smart RAG stages."""

    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    use_query_rewrite: Optional[bool] = None
    use_multi_query: Optional[bool] = None
    use_hyde: Optional[bool] = None
    use_reranking: Optional[bool] = None
    use_crag: Optional[bool] = None
    use_parent_expansion: bool = True
    use_grounding_check: Optional[bool] = None
    document_filter: Optional[list[str]] = Field(
        default=None,
        description="Optional list of doc_ids or filenames to restrict retrieval to.",
    )


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    chat_history: list[ChatMessageInput] = Field(default_factory=list, max_length=20)
    options: QueryOptions = Field(default_factory=QueryOptions)


class IndividualAnswer(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    document_id: str = Field(..., alias="Document ID")
    extracted_answer: str = Field(..., alias="Extracted Answer")
    citation: str = Field(..., alias="Citation")
    source_text: str = Field(default="", alias="Source Text")
    relevance_score: float = Field(default=0.0, alias="Relevance Score")
    grounded: bool = Field(default=True, alias="Grounded")


class SynthesizedTheme(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    theme: str = Field(..., alias="Theme")
    supporting_documents: str = Field(..., alias="Supporting Documents")
    highlight: str = Field(..., alias="Highlight")
    confidence: str = Field(default="medium", alias="Confidence")


class PipelineTrace(BaseModel):
    intent: str = "factual"
    retrieval_mode: str = "hybrid"
    rewritten_query: str = ""
    expanded_queries: list[str] = Field(default_factory=list)
    hyde_used: bool = False
    hyde_preview: str = ""
    crag_status: str = "not_run"
    crag_retried: bool = False
    candidates_dense: int = 0
    candidates_sparse: int = 0
    candidates_fused: int = 0
    candidates_reranked: int = 0
    reranker_backend: str = "none"
    parent_expansion_used: bool = False
    lost_in_middle_reordered: bool = False
    grounding_checked: bool = False
    unsupported_claims: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str = ""
    abstention: bool = False
    grounding_score: float = 1.0
    individual_answers: list[IndividualAnswer] = Field(default_factory=list)
    synthesized_themes: list[SynthesizedTheme] = Field(default_factory=list)
    pipeline_trace: PipelineTrace = Field(default_factory=PipelineTrace)


class UploadedFileResult(BaseModel):
    doc_id: Optional[str] = None
    filename: str
    status: Literal["indexed", "duplicate", "skipped", "error"]
    num_pages: int = 0
    num_parents: int = 0
    num_chunks: int = 0
    message: str = ""


class UploadResponse(BaseModel):
    message: str
    indexed_count: int
    skipped_count: int
    total_documents: int
    total_chunks: int
    results: list[UploadedFileResult] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    num_pages: int
    num_parents: int
    num_chunks: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_documents: int
    total_chunks: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    api_key_configured: bool
    llm_model: str
    embedding_model: str
    embedding_dimension: int
    ocr_available: bool
    local_cross_encoder_available: bool
    total_documents: int
    total_chunks: int
    persist_store: bool
