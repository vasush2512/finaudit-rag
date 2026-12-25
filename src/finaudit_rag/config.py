"""Typed configuration for FinAudit RAG with repo-root-safe default paths."""
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FINAUDIT_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FinAudit RAG — Compliance Document Intelligence"
    app_version: str = "1.0.0"
    environment: Literal["development", "test", "production"] = "production"

    # Storage & data paths (resolved safely from project root even if launched elsewhere)
    data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "runtime_data")
    corpus_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "corpus")
    eval_report_path: Path = Field(default_factory=lambda: PROJECT_ROOT / "eval" / "latest_report.json")
    auto_seed_corpus: bool = True

    # Chunking & retrieval parameters
    chunk_size: int = 650
    chunk_overlap: int = 120
    default_top_k: int = 5
    dense_candidates: int = 14
    bm25_candidates: int = 14
    rrf_k: int = 60
    dense_weight: float = 0.55
    bm25_weight: float = 0.45
    embedding_dim: int = 384

    # Guardrails & anti-hallucination thresholds
    abstention_threshold: float = 0.28
    min_lexical_overlap: float = 0.22
    semantic_override_threshold: float = 0.38
    max_upload_mb: int = 10
    rate_limit_rpm: int = 60
    rate_limit_max_keys: int = 10_000
    trust_proxy_headers: bool = False

    # LLM provider (auto-falls back to deterministic grounded synthesis if no key set)
    llm_provider: Literal["auto", "gemini", "groq", "extractive"] = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    llm_timeout_seconds: float = 20.0

    # CORS
    cors_origins: str = "*"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "finaudit.db"
