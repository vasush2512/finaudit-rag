# FinAudit RAG — Financial & Regulatory Compliance Document Intelligence

**Live Docker Demo:** http://152.67.0.8 · **OpenAPI Swagger:** http://152.67.0.8/docs · **GitHub:** https://github.com/vasush2512/finaudit-rag

A production-grade **Hybrid RAG (Retrieval-Augmented Generation)** engine built with **FastAPI, LangChain Core, ChromaDB, BM25, SQLite (WAL) Audit Telemetry, and Docker** for high-stakes Indian financial and regulatory compliance workflows (RBI Digital Lending, RBI KYC/AML & PMLA, GST ITC & E-Invoicing, Payment Aggregator & UPI TAT, and Corporate Internal Financial Controls).

---

## Why This Project Exists (Real-World Problem)

Compliance teams, auditors, and FinTech engineers constantly cross-check dense regulatory circulars where **exact clause numbers, deadlines, and penalties matter** (`Section 16(2)(aa)`, `GSTR-2B`, `RBI/2022-23/111`, `T+1`, `₹100/day`, `180 days`, `8 financial years`). Generic PDF chatbots fail in production offices for three reasons:
1. **Pure vector search misses exact statutory identifiers**, while **pure keyword search (BM25) misses everyday business paraphrases**.
2. **LLMs hallucinate compliance clauses and penalty numbers** when evidence is absent or out-of-jurisdiction.
3. **No production safety or auditability** — no inline page/section citations, no prompt-injection defense, no SQLite audit log, and no automated regression evaluation gate.

**FinAudit RAG** solves all three with a verifiable, audited, container-ready pipeline.

---

## Architecture

```mermaid
flowchart LR
    U["Compliance Analyst / API Client"] --> API["FastAPI + Bounded Rate Limiter + Security Headers"]
    API --> G1["Prompt-Injection Guardrail (Unicode-Normalized)"]
    G1 --> RET["Hybrid Retriever"]
    subgraph Retrieval ["Hybrid Search + Reranking"]
      RET --> D["ChromaDB Dense Vector Store (LangChain Embeddings)"]
      RET --> B["BM25Okapi Sparse Lexical Index"]
      D --> RRF["Reciprocal Rank Fusion (RRF) + Regulatory Reranker"]
      B --> RRF
    end
    RRF --> ABST["Calibrated Abstention Gate (Out-of-Scope & Foreign-Law Refusal)"]
    ABST --> GEN["Grounded Generator (Gemini Header Auth / Groq / Extractive Fallback)"]
    GEN --> VER["Citation & Numeric Faithfulness Verifier + Hallucination Fallback"]
    VER --> SQL["SQLite WAL Audit Log (Latency, Faithfulness, Abstentions)"]
    VER --> U
```

### Embedding Design Transparency
`FinancialSemanticEmbeddings` implements `langchain_core.embeddings.Embeddings` using deterministic, zero-download **signed feature hashing** (unigrams + word bigrams + character 4-grams + regulatory domain-concept vectors, L2-normalized to 384 dimensions). This guarantees **<10ms p95 latency**, **100% reproducible CI**, and **zero cold-start model download failures** in constrained containers — while staying drop-in replaceable with any neural LangChain `Embeddings` implementation (e.g., `BAAI/bge-small-en-v1.5` or Gemini `text-embedding-004`).

---

## Core Production Capabilities

- **Clause-Aware Ingestion & Hardened PDF Parsing:** Parses multi-page PDF (`pypdf`), Markdown, and TXT files while preserving page numbers and section headings, skipping editorial blockquotes, sanitizing filenames against path traversal, streaming uploads in 64 KB chunks with HTTP `413` protection, rejecting corrupt/encrypted PDFs cleanly with HTTP `400`, and deduplicating via SHA-256 with atomic ChromaDB rollback.
- **Hybrid Retrieval (ChromaDB + BM25 + RRF + Reranker):** Fuses dense semantic embeddings with sparse BM25 lexical scoring via signal-gated Reciprocal Rank Fusion and regulatory code boosting, with case-insensitive `category` and `doc_id` metadata filtering.
- **Anti-Hallucination Abstention & Faithfulness Fallback:** Refuses cleanly (`abstained: true`) on out-of-domain and foreign-jurisdiction traps (e.g., US SEC 10b-5, EU GDPR). Verifies every `[C1]` citation and comma-formatted Indian/international number (`₹25,000`, `₹5,00,000`), automatically falling back to deterministic grounded synthesis if an external LLM emits unfaithful or uncited output.
- **Prompt-Injection Defense:** Normalizes zero-width Unicode obfuscation and blocks instruction-override, role-hijack, and system-prompt extraction attacks before retrieval; wraps retrieved chunks inside `<evidence>` tags as untrusted data.
- **Production API & Security Hygiene:** Async FastAPI with `asyncio.to_thread` offloading, SSE token streaming (`Cache-Control: no-cache`, `X-Accel-Buffering: no`), thread-safe bounded sliding-window rate limiter with `Retry-After` & optional proxy support, HTTP security headers (`nosniff`, `DENY`, `Referrer-Policy`), Gemini API key passed strictly via `x-goog-api-key` header, and SQLite **WAL mode** with guaranteed connection cleanup.

---

## Automated Evaluation & Ablation Benchmarks (36 Golden Queries)

Measured via `python -m eval.run_eval` across **24 compliance questions** (14 exact statutory + 10 natural business paraphrases across 5 docs / 27 chunks), **6 unanswerable traps** (4 general + 2 foreign-law traps: US SEC 10b-5 & EU GDPR), and **6 prompt-injection attacks**:

| Retrieval Mode | Recall@3 | Recall@5 | MRR | Answer Fact Coverage | Avg Faithfulness | False Abstention | Unanswerable Abstention | Injection Block Rate | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid (ChromaDB + BM25 + RRF)** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **8.5 ms** |
| Dense Only (ChromaDB) | 95.8% | 100.0% | 0.948 | 97.2% | 100.0% | 0.0% | 100.0% | 100.0% | 7.3 ms |
| BM25 Only | 100.0% | 100.0% | 1.000 | 98.6% | 100.0% | 0.0% | 100.0% | 100.0% | 5.5 ms |

> **Key Takeaway:** Hybrid RRF outperforms **both** Dense-only (`+4.2%` Recall@3, `+0.052` MRR, `+2.8%` Fact Coverage) and BM25-only (`+1.4%` Fact Coverage on paraphrased business queries) while maintaining `100%` abstention on out-of-scope/foreign-law traps and `100%` prompt-injection blocking.

---

## Quick Start

### Local (Python 3.11+)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src uvicorn finaudit_rag.api:app --host 0.0.0.0 --port 8080 --workers 1
```
Open **http://localhost:8080** for the Compliance Console or **http://localhost:8080/docs** for OpenAPI Swagger docs.

### Docker
```bash
cp .env.example .env   # optional: set FINAUDIT_GEMINI_API_KEY or FINAUDIT_GROQ_API_KEY
docker compose up --build -d
```
*(Note: `--workers 1` is intentional because the embedded ChromaDB persistent client and in-memory BM25 mirror share a single process; for multi-worker horizontal scaling, swap to external Qdrant/OpenSearch + Redis.)*

### Run Linter, Pytest Suite & Evaluation Gate
```bash
ruff check src tests eval
pytest -v
python -m eval.run_eval
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Health status, indexed documents/chunks, active provider |
| `GET` | `/api/v1/documents` | List all indexed compliance documents |
| `POST` | `/api/v1/documents/upload` | Chunk-streamed upload & index PDF/MD/TXT (SHA-256 deduplicated, 413/400 guarded) |
| `DELETE` | `/api/v1/documents/{doc_id}` | Atomically delete document from ChromaDB, BM25, and SQLite |
| `POST` | `/api/v1/query` | Audited Hybrid/Dense/BM25 RAG query with citations, faithfulness & risk flags |
| `POST` | `/api/v1/query/stream` | SSE token-streaming RAG query (`Cache-Control: no-cache`, `X-Accel-Buffering: no`) |
| `GET` | `/api/v1/audit/metrics` | Live SQLite WAL telemetry (queries, abstention rate, avg faithfulness, p95 latency) |
| `GET` | `/api/v1/eval/latest` | Latest automated 36-query evaluation & ablation benchmark JSON |

---

## Tech Stack
- **Backend:** Python 3.11, FastAPI, Pydantic v2, Uvicorn, HTTPX, SQLite (WAL)
- **AI / RAG:** LangChain Core (`Embeddings`, `Document`, `ChatPromptTemplate`), ChromaDB, BM25 (`rank-bm25`), Reciprocal Rank Fusion (RRF), Gemini / Groq / Grounded Extractive fallback
- **Quality & DevOps:** Pytest (`68` automated tests), Pytest-Asyncio, Ruff, GitHub Actions CI, Multi-Stage Docker (non-root)
