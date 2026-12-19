"""Pydantic v2 data models for VeriCite ingestion, retrieval, verification, and API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
LLMBackend = Literal["extractive", "ollama", "openai", "gemini"]
ClaimVerdict = Literal["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]


class DocumentChunk(BaseModel):
    """A single indexed text passage extracted from a source document."""

    chunk_id: str
    doc_id: str
    title: str
    source_filename: str
    section: str = "General"
    page: int | None = None
    chunk_index: int
    text: str
    word_count: int


class DocumentInfo(BaseModel):
    """Summary metadata for an indexed document."""

    doc_id: str
    title: str
    source_filename: str
    chunk_count: int
    total_words: int
    preview: str


class RetrievedChunk(BaseModel):
    """A retrieved chunk with transparent per-stage ranking scores."""

    chunk: DocumentChunk
    rank: int
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0


class ClaimVerification(BaseModel):
    """NLI verification outcome for a single atomic claim."""

    claim_id: str
    text: str
    cited_indices: list[int] = Field(default_factory=list)
    verdict: ClaimVerdict
    entailment_score: float = Field(ge=0.0, le=1.0)
    neutral_score: float = Field(ge=0.0, le=1.0)
    contradiction_score: float = Field(ge=0.0, le=1.0)
    best_evidence_chunk_id: str | None = None
    best_evidence_snippet: str = ""
    explanation: str = ""
    re_retrieved: bool = False


class StageLatency(BaseModel):
    """Per-stage pipeline latency breakdown in milliseconds."""

    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    guardrail_ms: float = 0.0
    total_ms: float = 0.0


class QueryRequest(BaseModel):
    """Request payload for the RAG + verification endpoint."""

    query: str = Field(min_length=2, max_length=2000)
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=15)
    enable_guardrail: bool = True
    llm_backend: LLMBackend | None = None
    inject_hallucination: bool = False


class QueryResponse(BaseModel):
    """Complete RAG response with inline claim verifications and evidence chunks."""

    query: str
    retrieval_mode: RetrievalMode
    llm_backend_used: str
    raw_answer: str
    guarded_answer: str
    abstained: bool
    raw_faithfulness: float = Field(ge=0.0, le=1.0)
    guarded_faithfulness: float = Field(ge=0.0, le=1.0)
    supported_count: int
    unsupported_count: int
    contradicted_count: int
    claims: list[ClaimVerification] = Field(default_factory=list)
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    latency: StageLatency
    backends: dict[str, str] = Field(default_factory=dict)


class ModeEvalMetrics(BaseModel):
    """Aggregated IR, RAG faithfulness, and latency metrics for a retrieval mode."""

    mode: RetrievalMode
    guardrail_enabled: bool
    num_queries: int
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    faithfulness: float
    abstention_accuracy: float
    hallucination_catch_rate: float
    mean_latency_ms: float
    p95_latency_ms: float


class EvalQueryResult(BaseModel):
    """Per-query diagnostic record produced during benchmark evaluation."""

    id: str
    question: str
    category: str
    answerable: bool
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_5: float
    faithfulness: float
    abstained: bool
    contradiction_caught: bool | None = None
    latency_ms: float


class EvalSummary(BaseModel):
    """Full 4-mode ablation evaluation report."""

    generated_at: str
    corpus_doc_count: int
    corpus_chunk_count: int
    benchmark_size: int
    backends: dict[str, str] = Field(default_factory=dict)
    modes: list[ModeEvalMetrics] = Field(default_factory=list)
    per_query_best_mode: list[EvalQueryResult] = Field(default_factory=list)


class QueryHistoryItem(BaseModel):
    """Compact audit record stored in recent query telemetry."""

    timestamp: str
    query: str
    retrieval_mode: RetrievalMode
    llm_backend_used: str
    raw_faithfulness: float
    guarded_faithfulness: float
    abstained: bool
    total_ms: float
    claim_counts: dict[str, int]


class HealthResponse(BaseModel):
    """Service readiness and active ML backend telemetry."""

    status: Literal["ok"]
    version: str
    doc_count: int
    chunk_count: int
    backends: dict[str, str]
    offline_mode: bool
