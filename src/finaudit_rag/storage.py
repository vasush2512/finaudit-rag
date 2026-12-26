"""Thread-safe SQLite metadata registry and compliance query audit log (WAL mode, zero connection leaks)."""
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .models import AuditMetricsResponse, DocumentInfo


class AuditStore:
    """Thread-safe SQLite store with WAL mode, busy timeout, and guaranteed connection cleanup."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA busy_timeout = 5000")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    jurisdiction TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    chunk_count INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    ingested_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS query_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    provider_used TEXT NOT NULL,
                    grounded INTEGER NOT NULL,
                    abstained INTEGER NOT NULL,
                    faithfulness_score REAL NOT NULL,
                    confidence_score REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def get_journal_mode(self) -> str:
        with self._session() as conn:
            row = conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def get_by_sha256(self, sha256: str) -> DocumentInfo | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
            return DocumentInfo(**dict(row)) if row else None

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return DocumentInfo(**dict(row)) if row else None

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        title: str,
        category: str,
        jurisdiction: str,
        sha256: str,
        chunk_count: int,
        page_count: int,
    ) -> DocumentInfo:
        now = datetime.now(UTC).isoformat()
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO documents
                    (doc_id, filename, title, category, jurisdiction, sha256, chunk_count, page_count, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    title=excluded.title,
                    category=excluded.category,
                    chunk_count=excluded.chunk_count,
                    page_count=excluded.page_count,
                    ingested_at=excluded.ingested_at
                """,
                (doc_id, filename, title, category, jurisdiction, sha256, chunk_count, page_count, now),
            )
        return DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            title=title,
            category=category,
            jurisdiction=jurisdiction,
            sha256=sha256,
            chunk_count=chunk_count,
            page_count=page_count,
            ingested_at=now,
        )

    def list_documents(self) -> list[DocumentInfo]:
        with self._session() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY ingested_at DESC").fetchall()
            return [DocumentInfo(**dict(r)) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._session() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def log_query(
        self,
        request_id: str,
        question: str,
        retrieval_mode: str,
        provider_used: str,
        grounded: bool,
        abstained: bool,
        faithfulness_score: float,
        confidence_score: float,
        latency_ms: float,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO query_audit_log
                    (request_id, question, retrieval_mode, provider_used, grounded, abstained,
                     faithfulness_score, confidence_score, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    question[:500],
                    retrieval_mode,
                    provider_used,
                    int(grounded),
                    int(abstained),
                    round(faithfulness_score, 4),
                    round(confidence_score, 4),
                    round(latency_ms, 2),
                    now,
                ),
            )

    def get_metrics(self) -> AuditMetricsResponse:
        with self._session() as conn:
            docs = conn.execute("SELECT category, chunk_count FROM documents").fetchall()
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_q,
                    COALESCE(AVG(abstained), 0.0) AS abst_rate,
                    COALESCE(AVG(faithfulness_score), 0.0) AS avg_faith,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_lat
                FROM query_audit_log
                """
            ).fetchone()
            # shortcut: p95 over latest 1000 queries keeps RAM O(1); swap for HDR histogram if >10k RPM
            recent_lats = [
                r["latency_ms"]
                for r in conn.execute(
                    "SELECT latency_ms FROM query_audit_log ORDER BY id DESC LIMIT 1000"
                ).fetchall()
            ]

        total_docs = len(docs)
        total_chunks = sum(r["chunk_count"] for r in docs)
        cats: dict[str, int] = {}
        for r in docs:
            cats[r["category"]] = cats.get(r["category"], 0) + 1

        total_q = int(agg["total_q"]) if agg else 0
        if total_q == 0:
            return AuditMetricsResponse(
                total_documents=total_docs,
                total_chunks=total_chunks,
                total_queries=0,
                abstention_rate=0.0,
                avg_faithfulness=0.0,
                avg_latency_ms=0.0,
                p95_latency_ms=0.0,
                categories=cats,
            )

        recent_lats.sort()
        p95_idx = min(len(recent_lats) - 1, int(0.95 * len(recent_lats)))

        return AuditMetricsResponse(
            total_documents=total_docs,
            total_chunks=total_chunks,
            total_queries=total_q,
            abstention_rate=round(float(agg["abst_rate"]), 4),
            avg_faithfulness=round(float(agg["avg_faith"]), 4),
            avg_latency_ms=round(float(agg["avg_lat"]), 2),
            p95_latency_ms=round(float(recent_lats[p95_idx]), 2),
            categories=cats,
        )
