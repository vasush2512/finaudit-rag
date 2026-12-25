"""End-to-end FinAudit RAG orchestration pipeline with atomic rollback, non-blocking async I/O & hallucination fallback."""
import asyncio
import json
import logging
import time
import uuid
from pathlib import Path

from .config import Settings
from .generator import GroundedGenerator
from .guardrails import (
    detect_prompt_injection,
    extract_risk_flags,
    should_abstain,
    verify_citations_and_faithfulness,
)
from .ingestion import ALLOWED_EXTENSIONS, compute_sha256, parse_and_chunk, sanitize_filename
from .models import (
    AuditMetricsResponse,
    Citation,
    DocumentInfo,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from .retrieval import HybridRetriever
from .storage import AuditStore

logger = logging.getLogger("finaudit_rag")


class FinAuditPipeline:
    """Coordinated document ingestion, hybrid retrieval, safety guardrails, and audited generation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.store = AuditStore(self.settings.sqlite_path)
        self.retriever = HybridRetriever(self.settings)
        self.generator = GroundedGenerator(self.settings)

        if self.settings.auto_seed_corpus and self.retriever.chunk_count == 0:
            self.seed_corpus_directory(self.settings.corpus_dir)

    def seed_corpus_directory(self, corpus_dir: Path) -> int:
        if not corpus_dir.exists():
            return 0
        count = 0
        for path in sorted(corpus_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in {".md", ".txt", ".pdf"}:
                res = self.ingest_bytes(filename=path.name, content=path.read_bytes())
                if not res.deduplicated:
                    count += 1
        return count

    def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        category: str | None = None,
        jurisdiction: str = "India",
    ) -> IngestResponse:
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise ValueError(f"File exceeds {self.settings.max_upload_mb} MB limit.")
        if not content:
            raise ValueError("Uploaded file is empty.")

        # Validate filename & allowed extension BEFORE SHA-256 deduplication check
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

        sha = compute_sha256(content)
        existing = self.store.get_by_sha256(sha)
        if existing is not None:
            return IngestResponse(
                document=existing,
                deduplicated=True,
                message=f"Document '{existing.filename}' already indexed (SHA-256 deduplicated).",
            )

        parsed = parse_and_chunk(
            filename=filename,
            content=content,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            category=category,
            jurisdiction=jurisdiction,
        )
        self.retriever.add_chunks(parsed.chunks)
        try:
            doc_info = self.store.upsert_document(
                doc_id=parsed.doc_id,
                filename=parsed.filename,
                title=parsed.title,
                category=parsed.category,
                jurisdiction=parsed.jurisdiction,
                sha256=parsed.sha256,
                chunk_count=len(parsed.chunks),
                page_count=parsed.page_count,
            )
        except Exception:
            # Atomic rollback: never leave orphaned chunks in ChromaDB if SQLite write fails
            self.retriever.delete_by_doc_id(parsed.doc_id)
            raise

        return IngestResponse(
            document=doc_info,
            deduplicated=False,
            message=f"Indexed '{doc_info.title}' into {doc_info.chunk_count} compliance chunks.",
        )

    def list_documents(self) -> list[DocumentInfo]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        if self.store.get_document(doc_id) is None:
            return False
        # Delete from retrieval index first so deleted documents are never returned in search
        self.retriever.delete_by_doc_id(doc_id)
        return self.store.delete_document(doc_id)

    def health(self) -> HealthResponse:
        docs = self.store.list_documents()
        return HealthResponse(
            status="ok",
            version=self.settings.app_version,
            documents_indexed=len(docs),
            chunks_indexed=self.retriever.chunk_count,
            active_provider=self.generator.active_provider(),
            vector_store="chromadb+bm25",
        )

    def metrics(self) -> AuditMetricsResponse:
        return self.store.get_metrics()

    async def query(self, req: QueryRequest, request_id: str | None = None) -> QueryResponse:
        t0 = time.perf_counter()
        rid = request_id or f"req_{uuid.uuid4().hex[:10]}"

        # 1. Prompt-Injection Guardrail
        injection_reason = detect_prompt_injection(req.question)
        if injection_reason is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            resp = QueryResponse(
                request_id=rid,
                question=req.question,
                answer=(
                    "Request blocked by FinAudit compliance safety guardrail: prompt-injection or "
                    "instruction-override attempt detected. Ask a direct financial or regulatory question."
                ),
                grounded=False,
                abstained=True,
                abstention_reason=injection_reason,
                faithfulness_score=1.0,
                confidence_score=0.0,
                provider_used="guardrail-block",
                retrieval_mode=req.retrieval_mode,
                latency_ms=latency_ms,
                citations=[],
                risk_flags=[],
            )
            await asyncio.to_thread(
                self.store.log_query,
                rid, req.question, req.retrieval_mode, resp.provider_used,
                resp.grounded, resp.abstained, resp.faithfulness_score, resp.confidence_score, latency_ms,
            )
            return resp

        # 2. Hybrid Retrieval + Reranking (offloaded from asyncio event loop)
        retrieved = await asyncio.to_thread(
            self.retriever.retrieve,
            req.question,
            req.top_k,
            req.retrieval_mode,
            req.category,
            req.doc_id,
        )

        citations: list[Citation] = []
        chunk_texts: dict[str, str] = {}
        for idx, rc in enumerate(retrieved, start=1):
            cid = f"C{idx}"
            chunk_texts[cid] = rc.text
            citations.append(
                Citation(
                    citation_id=cid,
                    doc_id=str(rc.metadata.get("doc_id", "")),
                    doc_title=str(rc.metadata.get("doc_title", "Untitled")),
                    filename=str(rc.metadata.get("filename", "")),
                    category=str(rc.metadata.get("category", "General")),
                    section=str(rc.metadata.get("section", "Overview")),
                    page=int(rc.metadata.get("page", 1)),
                    chunk_id=rc.chunk_id,
                    score=rc.score,
                    dense_rank=rc.dense_rank,
                    bm25_rank=rc.bm25_rank,
                    excerpt=rc.text[:520].strip(),
                )
            )

        # 3. Anti-Hallucination Abstention Gate
        abstained, abst_reason, confidence = should_abstain(
            question=req.question,
            citations=citations,
            top_chunk_texts=[rc.text for rc in retrieved],
            abstention_threshold=self.settings.abstention_threshold,
            min_lexical_overlap=self.settings.min_lexical_overlap,
            semantic_override_threshold=self.settings.semantic_override_threshold,
        )

        if abstained:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            resp = QueryResponse(
                request_id=rid,
                question=req.question,
                answer=(
                    "I cannot provide a grounded compliance answer because the indexed regulatory "
                    "documents do not contain sufficient verifiable evidence for this question. "
                    "Please upload the relevant policy or circular to get a cited answer."
                ),
                grounded=False,
                abstained=True,
                abstention_reason=abst_reason,
                faithfulness_score=1.0,
                confidence_score=confidence,
                provider_used="abstention-gate",
                retrieval_mode=req.retrieval_mode,
                latency_ms=latency_ms,
                citations=citations[:2],
                risk_flags=[],
            )
            await asyncio.to_thread(
                self.store.log_query,
                rid, req.question, req.retrieval_mode, resp.provider_used,
                resp.grounded, resp.abstained, resp.faithfulness_score, resp.confidence_score, latency_ms,
            )
            return resp

        # 4. Grounded Generation + Citation Verification + Hallucination Fallback
        raw_answer, provider_used = await self.generator.generate(req.question, citations, chunk_texts)
        verified_answer, faithfulness = verify_citations_and_faithfulness(raw_answer, citations, chunk_texts)

        # If an external LLM produces an unfaithful or uncited answer, automatically fall back to grounded synthesis
        if provider_used != "grounded-extractive" and faithfulness < 0.5:
            logger.warning(
                json.dumps(
                    {
                        "event": "hallucination_guard_fallback",
                        "request_id": rid,
                        "provider": provider_used,
                        "faithfulness_score": faithfulness,
                    }
                )
            )
            fallback_raw = await asyncio.to_thread(
                self.generator.extractive_synthesize, req.question, citations, chunk_texts
            )
            verified_answer, faithfulness = verify_citations_and_faithfulness(
                fallback_raw, citations, chunk_texts
            )
            provider_used = "grounded-extractive-fallback"

        risk_flags = extract_risk_flags(citations, chunk_texts)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        resp = QueryResponse(
            request_id=rid,
            question=req.question,
            answer=verified_answer,
            grounded=faithfulness >= 0.5,
            abstained=False,
            abstention_reason=None,
            faithfulness_score=faithfulness,
            confidence_score=confidence,
            provider_used=provider_used,
            retrieval_mode=req.retrieval_mode,
            latency_ms=latency_ms,
            citations=citations,
            risk_flags=risk_flags,
        )
        await asyncio.to_thread(
            self.store.log_query,
            rid, req.question, req.retrieval_mode, resp.provider_used,
            resp.grounded, resp.abstained, resp.faithfulness_score, resp.confidence_score, latency_ms,
        )
        return resp
