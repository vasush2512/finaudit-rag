"""FastAPI HTTP integration tests: PDF upload, security headers, SSE, rate limiter, validation & errors."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from finaudit_rag.api import create_app
from finaudit_rag.config import Settings
from tests.test_rag_engine import build_encrypted_pdf, build_real_multipage_pdf

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "api_runtime",
        corpus_dir=CORPUS_DIR,
        llm_provider="extractive",
        auto_seed_corpus=True,
        rate_limit_rpm=50,
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        yield tc


def test_health_ui_and_security_headers(client: TestClient):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["documents_indexed"] == 5
    assert body["chunks_indexed"] > 10
    assert "X-Request-ID" in res.headers
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert res.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"

    ui = client.get("/")
    assert ui.status_code == 200
    assert "FinAudit RAG" in ui.text
    assert "Compliance Notice" in ui.text


def test_query_endpoint_and_audit_metrics(client: TestClient):
    q = client.post(
        "/api/v1/query",
        json={
            "question": "Within how many hours must cybersecurity incidents be reported to CERT-In?",
            "retrieval_mode": "hybrid",
        },
    )
    assert q.status_code == 200
    data = q.json()
    assert data["abstained"] is False
    assert "6 hours" in data["answer"]
    assert data["citations"]

    metrics = client.get("/api/v1/audit/metrics").json()
    assert metrics["total_queries"] == 1
    assert metrics["avg_faithfulness"] > 0.8


def test_whitespace_query_rejected_with_422_and_not_logged(client: TestClient):
    bad = client.post("/api/v1/query", json={"question": "     \t\n   "})
    assert bad.status_code == 422
    metrics = client.get("/api/v1/audit/metrics").json()
    assert metrics["total_queries"] == 0


def test_unicode_emoji_and_sql_injection_inputs_handled_safely(client: TestClient):
    r1 = client.post("/api/v1/query", json={"question": "🚀🔥💰???"})
    assert r1.status_code == 200
    assert r1.json()["abstained"] is True

    r2 = client.post(
        "/api/v1/query",
        json={"question": "What is Re-KYC cycle?", "category": "' OR 1=1; DROP TABLE documents;--"},
    )
    assert r2.status_code == 200
    assert r2.json()["abstained"] is True
    # Documents table remains completely intact
    assert len(client.get("/api/v1/documents").json()) == 5


def test_streaming_sse_endpoint_and_proxy_headers(client: TestClient):
    with client.stream(
        "POST",
        "/api/v1/query/stream",
        json={"question": "What is the PMLA record retention period?", "retrieval_mode": "hybrid"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"
        body = "".join(resp.iter_text())
    assert "event: metadata" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "5 years" in body


def test_upload_real_pdf_corrupt_pdf_encrypted_pdf_and_path_traversal(client: TestClient):
    # 1. Valid multi-page PDF upload
    pdf_bytes = build_real_multipage_pdf(
        [
            "Treasury Circular Page 1: Minimum SLR ratio is 18 percent.",
            "Treasury Circular Page 2: Intraday overdraft cap is 50 crore rupees.",
        ]
    )
    ok = client.post(
        "/api/v1/documents/upload",
        files={"file": ("treasury_2026.pdf", pdf_bytes, "application/pdf")},
        data={"category": "Treasury"},
    )
    assert ok.status_code == 201
    assert ok.json()["document"]["page_count"] == 2

    # 2. Corrupt PDF returns 400 (NOT 500)
    corrupt = client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.pdf", b"%PDF-1.4\nGARBAGE_BYTES", "application/pdf")},
    )
    assert corrupt.status_code == 400
    assert "corrupted" in corrupt.json()["detail"].lower()

    # 3. Encrypted PDF returns 400 (NOT 500)
    enc = client.post(
        "/api/v1/documents/upload",
        files={"file": ("locked.pdf", build_encrypted_pdf(), "application/pdf")},
    )
    assert enc.status_code == 400
    assert "encrypted" in enc.json()["detail"].lower()

    # 4. Path traversal filename is sanitized
    trav = client.post(
        "/api/v1/documents/upload",
        files={"file": ("../../etc/passwd.txt", b"# Safe Policy\n## 1. Rule\nAudit checks run monthly.\n", "text/plain")},
    )
    assert trav.status_code == 201
    assert trav.json()["document"]["filename"] == "passwd.txt"
    assert ".." not in trav.json()["document"]["filename"]


def test_oversized_upload_returns_413(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "size_runtime",
        corpus_dir=CORPUS_DIR,
        llm_provider="extractive",
        auto_seed_corpus=False,
        max_upload_mb=1,
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        big = b"A" * (1024 * 1024 + 512)
        res = tc.post(
            "/api/v1/documents/upload",
            files={"file": ("huge.txt", big, "text/plain")},
        )
        assert res.status_code == 413


def test_upload_deduplicate_and_delete_endpoints(client: TestClient):
    payload = b"# Vendor Risk Policy\n## 1. SLA\nCritical vendor downtime exceeding 4 hours triggers a 10% fee credit.\n"
    r1 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("vendor_sla.md", payload, "text/markdown")},
        data={"category": "Vendor Risk"},
    )
    assert r1.status_code == 201
    assert r1.json()["deduplicated"] is False
    doc_id = r1.json()["document"]["doc_id"]

    r2 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("vendor_sla_copy.md", payload, "text/markdown")},
    )
    assert r2.status_code == 201
    assert r2.json()["deduplicated"] is True

    bad = client.post(
        "/api/v1/documents/upload",
        files={"file": ("script.sh", b"echo hi", "text/plain")},
    )
    assert bad.status_code == 400

    d1 = client.delete(f"/api/v1/documents/{doc_id}")
    assert d1.status_code == 200
    d2 = client.delete(f"/api/v1/documents/{doc_id}")
    assert d2.status_code == 404


def test_rate_limiter_429_retry_after_and_proxy_isolation(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "rl_runtime",
        corpus_dir=CORPUS_DIR,
        llm_provider="extractive",
        auto_seed_corpus=True,
        rate_limit_rpm=2,
        trust_proxy_headers=True,
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        for _ in range(2):
            r = tc.post(
                "/api/v1/query",
                json={"question": "What is the Re-KYC cycle?"},
                headers={"X-Forwarded-For": "10.0.0.1"},
            )
            assert r.status_code == 200
        blocked = tc.post(
            "/api/v1/query",
            json={"question": "What is the Re-KYC cycle?"},
            headers={"X-Forwarded-For": "10.0.0.1"},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1

        # Distinct IP behind trusted proxy gets its own bucket
        other_ip = tc.post(
            "/api/v1/query",
            json={"question": "What is the Re-KYC cycle?"},
            headers={"X-Forwarded-For": "10.0.0.2"},
        )
        assert other_ip.status_code == 200
