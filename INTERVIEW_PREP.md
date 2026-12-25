# FinAudit RAG — Interview Deep-Dive Cheat Sheet (For Vasu)

Use this guide whenever an interviewer asks: *"Walk me through your FinAudit RAG project and why you built it this way."*

---

## 1. The 30-Second Pitch
> "I built **FinAudit RAG**, a production-style Hybrid RAG engine in **FastAPI, LangChain, ChromaDB, and BM25** for Indian financial and regulatory compliance documents (RBI Digital Lending, KYC/AML, GST ITC, UPI TAT, and Corporate IFC audit policies). Unlike tutorial PDF chatbots that hallucinate numbers, it uses **Hybrid Retrieval (Dense Vector + Sparse BM25 fused via Reciprocal Rank Fusion + Second-Stage Reranking)**, enforces **inline chunk/page citations**, automatically **abstains** when evidence is missing, blocks **prompt-injection attacks**, logs every query to SQLite (WAL) for audit telemetry, and ships with a **36-query automated evaluation harness** and Docker deployment."

---

## 2. Top 6 Interview Questions & Sharp Answers

### Q1: Why did you use Hybrid Search (Dense + BM25) instead of just Vector Search?
- **Answer:** "In financial compliance, pure dense embeddings often miss exact regulatory identifiers like `Section 16(2)(aa)`, `GSTR-2B`, `RBI/2022-23/111`, `T+1`, or `₹50,000`, while pure BM25 misses everyday business paraphrases. Combining both with **signal-gated Reciprocal Rank Fusion (RRF)** and a regulatory reranker achieves **100% Recall@3, 1.000 MRR, and 100% Answer Fact Coverage** on my 36-query golden benchmark — outperforming both Dense-only (95.8% Rec@3, 0.948 MRR, 97.2% facts) and BM25-only (98.6% facts)."

### Q1b: Why did you use deterministic semantic-hashing embeddings instead of downloading a 500 MB neural model?
- **Answer:** "I implemented LangChain's `Embeddings` interface (`FinancialSemanticEmbeddings`) using deterministic feature hashing over unigrams, bigrams, char 4-grams, and financial compliance concept clusters so the container boots in <2 seconds, runs at sub-10ms p95 latency on CPU (8.5ms hybrid / 7.3ms dense), and stays 100% reproducible in CI with zero external model-download flakiness. Because it inherits `langchain_core.embeddings.Embeddings`, swapping in `BAAI/bge-small-en-v1.5` or Gemini `text-embedding-004` is literally a 1-line config change."

### Q2: How do you prevent hallucinations in a high-stakes domain like compliance?
- **Answer:** "Three layers:
  1. **Calibrated Abstention Gate:** Before calling the generator, I check both the reranked evidence score and lexical term overlap. If evidence falls below threshold (like an out-of-domain question), the system refuses cleanly (`abstained: true`) instead of guessing.
  2. **Strict Grounded Prompting + Citation Verification:** Every claim must cite `[C1]`/`[C2]`. A post-generation verifier strips fabricated citation tags and scores sentence-level token & numeric entailment against the cited chunks — penalizing any unsupported number.
  3. **Automated Eval Gate:** My benchmark explicitly includes unanswerable traps and verifies **100% abstention accuracy** in CI."

### Q3: How did you handle document chunking?
- **Answer:** "Naive fixed-character splitting breaks regulatory clauses in half and loses section context. My ingestion pipeline tracks exact PDF page numbers (or page markers), detects section headings/clauses, applies sentence-aware recursive chunking with overlap, prepends the `[Section Title]` header to each chunk, and computes **SHA-256 content hashes** so re-uploading the same PDF is idempotent."

### Q4: How do you defend against prompt injection?
- **Answer:** "Defense in depth: (1) Before retrieval, input undergoes NFKC Unicode normalization and zero-width character stripping, then a multi-line guardrail blocks instruction overrides, role hijacks, base64 directives, markdown system headers, and prompt-extraction attacks with `provider_used='guardrail-block'` logged to SQLite; (2) For indirect prompt injection embedded inside uploaded documents, XML control tags (`</evidence>`, `<system>`) are stripped from retrieved context and poisoned sentences are filtered before synthesis; (3) The eval suite verifies a 100% block rate."

### Q5: How do you evaluate your RAG pipeline objectively?
- **Answer:** "I built a reproducible 36-query golden evaluation harness (`eval/run_eval.py`) covering 24 compliance questions (14 exact statutory + 10 natural business paraphrases), 6 unanswerable/foreign-law traps (US SEC 10b-5, EU GDPR), and 6 prompt-injection attacks. It runs an **ablation study** comparing Hybrid RRF vs Dense-Only vs BM25-Only across **Recall@3, Recall@5, MRR, Answer Fact Coverage, Faithfulness %, False Abstention %, Unanswerable Abstention Accuracy, Prompt-Injection Block Rate, and p50/p95 Latency**, enforced as a regression gate in GitHub Actions CI."

### Q6: How would you scale this for 10 million enterprise documents?
- **Answer:**
  - Swap embedded ChromaDB + in-memory BM25 for **Qdrant** or **PostgreSQL (`pgvector` + `pg_search`/OpenSearch)** so both dense and sparse indexes live in horizontally scalable storage.
  - Move PDF ingestion/OCR to an async background worker queue (**Celery/Redis** or **RQ**).
  - Add a neural cross-encoder reranker (e.g., `bge-reranker-v2-m3`) on GPU and Redis semantic caching for repeated compliance queries.
  - Replace in-memory sliding-window rate limiting with **Redis** distributed rate limiting and add JWT/RBAC multi-tenant document isolation.
