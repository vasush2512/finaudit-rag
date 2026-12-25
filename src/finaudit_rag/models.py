"""Pydantic v2 request, response, and domain schemas with strict input sanitization."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    title: str
    category: str
    jurisdiction: str = "India"
    sha256: str
    chunk_count: int
    page_count: int
    ingested_at: str


class IngestResponse(BaseModel):
    document: DocumentInfo
    deduplicated: bool = False
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=12)
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    category: str | None = Field(default=None, max_length=64)
    doc_id: str | None = Field(default=None, max_length=64)

    @field_validator("question")
    @classmethod
    def validate_question_non_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("category", "doc_id")
    @classmethod
    def normalize_optional_filter(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None


class Citation(BaseModel):
    citation_id: str
    doc_id: str
    doc_title: str
    filename: str = ""
    category: str
    section: str
    page: int
    chunk_id: str
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    excerpt: str


class RiskFlag(BaseModel):
    severity: Literal["HIGH", "MEDIUM", "INFO"]
    tag: str
    clause_excerpt: str
    citation_id: str


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    grounded: bool
    abstained: bool
    abstention_reason: str | None = None
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    confidence_score: float = Field(ge=0.0, le=1.0)
    provider_used: str
    retrieval_mode: str
    latency_ms: float
    citations: list[Citation] = Field(default_factory=list)
    risk_flags: list[RiskFlag] = Field(default_factory=list)


class AuditMetricsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    total_queries: int
    abstention_rate: float
    avg_faithfulness: float
    avg_latency_ms: float
    p95_latency_ms: float
    categories: dict[str, int]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    documents_indexed: int
    chunks_indexed: int
    active_provider: str
    vector_store: str = "chromadb+bm25"
