"""Production FastAPI application for FinAudit RAG with hardened security, bounded rate limiting & SSE."""
import asyncio
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, Settings
from .models import (
    AuditMetricsResponse,
    DocumentInfo,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from .pipeline import FinAuditPipeline

logger = logging.getLogger("finaudit_rag")
logging.basicConfig(level=logging.INFO, format="%(message)s")

UPLOAD_CHUNK_BYTES = 64 * 1024
REQ_ID_CLEAN_RE = re.compile(r"[^a-zA-Z0-9._-]")


def _sanitize_request_id(raw: str | None) -> str:
    if not raw:
        return f"req_{uuid.uuid4().hex[:10]}"
    cleaned = REQ_ID_CLEAN_RE.sub("", raw.strip())[:64]
    return cleaned or f"req_{uuid.uuid4().hex[:10]}"


class RateLimiter:
    """Thread-safe sliding-window per-IP rate limiter with bounded memory eviction."""

    def __init__(self, max_requests_per_minute: int, max_keys: int = 10_000) -> None:
        self.rpm = max_requests_per_minute
        self.max_keys = max(100, max_keys)
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._calls = 0

    @property
    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._hits)

    def _evict_stale_locked(self, now: float) -> None:
        stale = [k for k, q in self._hits.items() if not q or now - q[-1] > 60.0]
        for k in stale:
            del self._hits[k]
        # Hard cap safeguard against IP-spoofing floods
        if len(self._hits) > self.max_keys:
            oldest = sorted(self._hits.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
            for k, _ in oldest[: len(self._hits) - self.max_keys]:
                del self._hits[k]

    def allow(self, key: str) -> tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        if self.rpm <= 0:
            return True, 0
        now = time.monotonic()
        with self._lock:
            self._calls += 1
            if self._calls % 256 == 0 or len(self._hits) > self.max_keys:
                self._evict_stale_locked(now)

            q = self._hits.get(key)
            if q is None:
                q = deque()
                self._hits[key] = q

            while q and now - q[0] > 60.0:
                q.popleft()

            if len(q) >= self.rpm:
                retry_after = max(1, math.ceil(60.0 - (now - q[0])))
                return False, retry_after

            q.append(now)
            return True, 0


def _resolve_client_ip(request: Request, trust_proxy_headers: bool) -> str:
    if trust_proxy_headers:
        xff = request.headers.get("X-Forwarded-For", "")
        if xff:
            first_hop = xff.split(",")[0].strip()
            if first_hop:
                return first_hop
    return request.client.host if request.client else "unknown"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    pipeline_holder: dict[str, FinAuditPipeline] = {}
    limiter = RateLimiter(cfg.rate_limit_rpm, max_keys=cfg.rate_limit_max_keys)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        pipeline_holder["pipeline"] = FinAuditPipeline(cfg)
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Production Hybrid RAG Engine (ChromaDB + BM25 + RRF Reranking + Strict Citations + "
            "Anti-Hallucination Abstention + Prompt-Injection Guardrails) for Financial & Regulatory Compliance."
        ),
        lifespan=lifespan,
    )
    app.state.rate_limiter = limiter

    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def sanitized_global_exception_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:10]}")
        logger.error(
            json.dumps(
                {
                    "event": "unhandled_exception",
                    "request_id": req_id,
                    "path": request.url.path,
                    "error_type": type(exc).__name__,
                }
            )
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )

    @app.middleware("http")
    async def request_context_security_and_rate_limit(request: Request, call_next):
        req_id = _sanitize_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = req_id

        if request.url.path.startswith("/api/v1/query") or request.url.path.startswith("/api/v1/documents/upload"):
            client_ip = _resolve_client_ip(request, cfg.trust_proxy_headers)
            allowed, retry_after = limiter.allow(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Please retry shortly.", "request_id": req_id},
                    headers={
                        "X-Request-ID": req_id,
                        "Retry-After": str(retry_after),
                        "X-Content-Type-Options": "nosniff",
                        "X-Frame-Options": "DENY",
                    },
                )

        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": req_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "latency_ms": elapsed_ms,
                }
            )
        )
        return response

    def get_pipeline() -> FinAuditPipeline:
        if "pipeline" not in pipeline_holder:
            pipeline_holder["pipeline"] = FinAuditPipeline(cfg)
        return pipeline_holder["pipeline"]

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
    async def health():
        return await asyncio.to_thread(get_pipeline().health)

    @app.get("/api/v1/documents", response_model=list[DocumentInfo], tags=["Documents"])
    async def list_documents():
        return await asyncio.to_thread(get_pipeline().list_documents)

    @app.post(
        "/api/v1/documents/upload",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
    )
    async def upload_document(
        file: Annotated[UploadFile, File(...)],
        category: Annotated[str | None, Form(max_length=64)] = None,
        jurisdiction: Annotated[str, Form(max_length=64)] = "India",
    ):
        if not file.filename:
            raise HTTPException(status_code=400, detail="Filename is required.")

        # Stream-read in bounded chunks to prevent OOM DoS on oversized uploads
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        buf = bytearray()
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"File exceeds {cfg.max_upload_mb} MB upload limit.",
                )

        try:
            return await asyncio.to_thread(
                get_pipeline().ingest_bytes,
                filename=file.filename,
                content=bytes(buf),
                category=category,
                jurisdiction=jurisdiction,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/documents/{doc_id}", tags=["Documents"])
    async def delete_document(doc_id: str):
        deleted = await asyncio.to_thread(get_pipeline().delete_document, doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"deleted": True, "doc_id": doc_id}

    @app.post("/api/v1/query", response_model=QueryResponse, tags=["RAG Query"])
    async def query_compliance(req: QueryRequest, request: Request):
        rid = getattr(request.state, "request_id", None)
        return await get_pipeline().query(req, request_id=rid)

    @app.post("/api/v1/query/stream", tags=["RAG Query"])
    async def query_compliance_stream(req: QueryRequest, request: Request):
        rid = getattr(request.state, "request_id", None)
        pipe = get_pipeline()

        async def event_stream():
            try:
                result = await pipe.query(req, request_id=rid)
                meta_payload = {
                    "request_id": result.request_id,
                    "grounded": result.grounded,
                    "abstained": result.abstained,
                    "faithfulness_score": result.faithfulness_score,
                    "confidence_score": result.confidence_score,
                    "provider_used": result.provider_used,
                    "retrieval_mode": result.retrieval_mode,
                    "latency_ms": result.latency_ms,
                    "citations": [c.model_dump() for c in result.citations],
                    "risk_flags": [rf.model_dump() for rf in result.risk_flags],
                }
                yield f"event: metadata\ndata: {json.dumps(meta_payload)}\n\n"
                async for chunk in pipe.generator.stream_tokens(result.answer):
                    if await request.is_disconnected():
                        return
                    yield f"event: token\ndata: {json.dumps({'token': chunk})}\n\n"
                yield "event: done\ndata: {}\n\n"
            except Exception as exc:
                logger.error(
                    json.dumps(
                        {
                            "event": "sse_stream_error",
                            "request_id": rid,
                            "error_type": type(exc).__name__,
                        }
                    )
                )
                yield f"event: error\ndata: {json.dumps({'detail': 'Stream processing failed', 'request_id': rid})}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/audit/metrics", response_model=AuditMetricsResponse, tags=["Observability"])
    async def audit_metrics():
        return await asyncio.to_thread(get_pipeline().metrics)

    @app.get("/api/v1/eval/latest", tags=["Observability"])
    async def latest_eval_report():
        report_path = Path(cfg.eval_report_path)
        if not report_path.exists():
            return {"available": False, "message": "Run `python -m eval.run_eval` to generate benchmarks."}
        raw = await asyncio.to_thread(report_path.read_text, encoding="utf-8")
        return json.loads(raw)

    static_dir = PROJECT_ROOT / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_ui():
            index_file = static_dir / "index.html"
            if index_file.exists():
                return FileResponse(str(index_file))
            return {"name": cfg.app_name, "docs": "/docs"}

    return app


app = create_app()
