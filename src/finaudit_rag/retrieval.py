"""Hybrid Retrieval Engine: ChromaDB Dense Vector Store + BM25 Sparse Index + RRF + Reranker."""
import json
import logging
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chromadb
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import Settings
from .embeddings import FinancialSemanticEmbeddings, tokenize
from .guardrails import compute_concept_overlap, compute_lexical_overlap

logger = logging.getLogger("finaudit_rag")

CODE_NUM_RE = re.compile(
    r"\b(?:section\s+\d+[\w().-]*|gstr-\d\w*|rbi/[\d-]+|t\+\d+|\d[\d,]*(?:\.\d+)?%?|₹\s?[\d,]+)\b",
    re.I,
)


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_sim: float = 0.0
    bm25_norm: float = 0.0


class HybridRetriever:
    """Thread-safe persistent ChromaDB + BM25 hybrid search with RRF & second-stage reranking."""

    COLLECTION_NAME = "finaudit_compliance_chunks"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = FinancialSemanticEmbeddings(dim=settings.embedding_dim)
        self._lock = threading.RLock()

        chroma_dir = Path(settings.chroma_dir)
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        self._chunk_ids: list[str] = []
        self._chunk_texts: list[str] = []
        self._chunk_metas: list[dict] = []
        self._chunk_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._rebuild_bm25_from_chroma()

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunk_ids)

    def _rebuild_bm25_from_chroma(self) -> None:
        with self._lock:
            total = self._collection.count()
            if total == 0:
                self._chunk_ids = []
                self._chunk_texts = []
                self._chunk_metas = []
                self._chunk_tokens = []
                self._bm25 = None
                return

            data = self._collection.get(include=["documents", "metadatas"])
            self._chunk_ids = list(data.get("ids") or [])
            self._chunk_texts = list(data.get("documents") or [])
            self._chunk_metas = [dict(m or {}) for m in (data.get("metadatas") or [])]
            self._chunk_tokens = [tokenize(t) for t in self._chunk_texts]
            non_empty = [toks if toks else ["_empty_"] for toks in self._chunk_tokens]
            self._bm25 = BM25Okapi(non_empty) if non_empty else None

    def add_chunks(self, chunks: list[Document]) -> int:
        if not chunks:
            return 0
        ids = [str(c.metadata["chunk_id"]) for c in chunks]
        texts = [c.page_content for c in chunks]
        metas = [dict(c.metadata) for c in chunks]
        embeddings = self.embedder.embed_documents(texts)

        with self._lock:
            self._collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metas,
                embeddings=embeddings,
            )
            self._rebuild_bm25_from_chroma()
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        with self._lock:
            self._collection.delete(where={"doc_id": doc_id})
            self._rebuild_bm25_from_chroma()

    def _matches_filter(self, meta: dict, category: str | None, doc_id: str | None) -> bool:
        if category:
            cat_l = category.lower()
            meta_cat = str(meta.get("category_norm") or meta.get("category") or "").lower()
            if meta_cat != cat_l:
                return False
        if doc_id and meta.get("doc_id") != doc_id:
            return False
        return True

    def _chroma_where(self, category: str | None, doc_id: str | None) -> dict | None:
        clauses: list[dict] = []
        if category:
            clauses.append({"category_norm": category.lower()})
        if doc_id:
            clauses.append({"doc_id": doc_id})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def _dense_search(
        self, query: str, n_results: int, category: str | None, doc_id: str | None
    ) -> dict[str, tuple[int, float, str, dict]]:
        total = self._collection.count()
        if total == 0:
            return {}
        q_emb = self.embedder.embed_query(query)
        where = self._chroma_where(category, doc_id)
        try:
            res = self._collection.query(
                query_embeddings=[q_emb],
                n_results=min(n_results, total),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning(json.dumps({"event": "chroma_query_error", "error": type(exc).__name__}))
            return {}

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        out: dict[str, tuple[int, float, str, dict]] = {}
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(ids, docs, metas, dists, strict=False), start=1
        ):
            raw_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            # Calibrate sparse-hashing cosine range so meaningful semantic matches align with BM25 scale
            cal_sim = min(1.0, raw_sim ** 0.72) if raw_sim > 0.0 else 0.0
            out[cid] = (rank, cal_sim, doc, dict(meta or {}))
        return out

    def _bm25_search(
        self, query: str, n_results: int, category: str | None, doc_id: str | None
    ) -> dict[str, tuple[int, float, str, dict]]:
        if self._bm25 is None or not self._chunk_ids:
            return {}
        q_tokens = tokenize(query)
        if not q_tokens:
            return {}
        raw_scores = self._bm25.get_scores(q_tokens)
        scored: list[tuple[float, int]] = []
        for idx, score in enumerate(raw_scores):
            if score <= 0.0:
                continue
            if not self._matches_filter(self._chunk_metas[idx], category, doc_id):
                continue
            scored.append((float(score), idx))

        if not scored:
            return {}
        scored.sort(key=lambda x: x[0], reverse=True)
        top_scored = scored[:n_results]
        max_s = top_scored[0][0] if top_scored[0][0] > 0 else 1.0

        out: dict[str, tuple[int, float, str, dict]] = {}
        for rank, (sc, idx) in enumerate(top_scored, start=1):
            norm_s = min(1.0, (sc / max_s) * (1.0 - math.exp(-sc / 3.5)))
            cid = self._chunk_ids[idx]
            out[cid] = (rank, norm_s, self._chunk_texts[idx], self._chunk_metas[idx])
        return out

    def _rerank_score(
        self,
        query: str,
        text: str,
        dense_sim: float,
        bm25_norm: float,
        rrf_norm: float,
        mode: Literal["hybrid", "dense", "bm25"],
    ) -> float:
        overlap = compute_lexical_overlap(query, text)
        concept_ov = compute_concept_overlap(query, text)

        q_codes = {m.group(0).lower().replace(" ", "") for m in CODE_NUM_RE.finditer(query)}
        code_bonus = 0.0
        if q_codes:
            t_norm = text.lower().replace(" ", "")
            matched = sum(1 for c in q_codes if c in t_norm)
            code_bonus = 0.14 * (matched / len(q_codes))

        signal_strength = max(dense_sim, bm25_norm)
        effective_rrf = rrf_norm * signal_strength

        if mode == "dense":
            base = 0.55 * dense_sim + 0.25 * max(overlap, 0.85 * concept_ov) + 0.20 * effective_rrf
        elif mode == "bm25":
            base = 0.55 * bm25_norm + 0.35 * overlap + 0.10 * effective_rrf
        else:
            # Hybrid fuses dense semantic similarity, BM25 exactness, concept/lexical match & gated RRF
            sem_lex = max(overlap, 0.85 * concept_ov)
            base = 0.28 * dense_sim + 0.24 * bm25_norm + 0.28 * sem_lex + 0.20 * effective_rrf

        return round(min(1.0, max(0.0, base + code_bonus)), 4)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
        category: str | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedChunk]:
        with self._lock:
            if not self._chunk_ids:
                return []

            dense_hits = (
                self._dense_search(query, max(top_k * 2, self.settings.dense_candidates), category, doc_id)
                if mode in ("hybrid", "dense")
                else {}
            )
            bm25_hits = (
                self._bm25_search(query, max(top_k * 2, self.settings.bm25_candidates), category, doc_id)
                if mode in ("hybrid", "bm25")
                else {}
            )

            all_cids = set(dense_hits.keys()) | set(bm25_hits.keys())
            if not all_cids:
                return []

            rrf_k = self.settings.rrf_k
            max_possible_rrf = (
                (self.settings.dense_weight / (rrf_k + 1) if mode in ("hybrid", "dense") else 0.0)
                + (self.settings.bm25_weight / (rrf_k + 1) if mode in ("hybrid", "bm25") else 0.0)
            ) or 1.0

            candidates: list[RetrievedChunk] = []
            for cid in all_cids:
                d_info = dense_hits.get(cid)
                b_info = bm25_hits.get(cid)
                text = d_info[2] if d_info else b_info[2]  # type: ignore[index]
                meta = d_info[3] if d_info else b_info[3]  # type: ignore[index]
                d_rank = d_info[0] if d_info else None
                b_rank = b_info[0] if b_info else None
                d_sim = d_info[1] if d_info else 0.0
                b_norm = b_info[1] if b_info else 0.0

                rrf = 0.0
                if d_rank is not None:
                    rrf += self.settings.dense_weight / (rrf_k + d_rank)
                if b_rank is not None:
                    rrf += self.settings.bm25_weight / (rrf_k + b_rank)
                rrf_norm = min(1.0, rrf / max_possible_rrf)

                final_score = self._rerank_score(query, text, d_sim, b_norm, rrf_norm, mode)
                candidates.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        text=text,
                        metadata=meta,
                        score=final_score,
                        dense_rank=d_rank,
                        bm25_rank=b_rank,
                        dense_sim=round(d_sim, 4),
                        bm25_norm=round(b_norm, 4),
                    )
                )

            candidates.sort(key=lambda c: (c.score, c.dense_sim + c.bm25_norm), reverse=True)

            selected: list[RetrievedChunk] = []
            seen_prefixes: set[str] = set()
            for cand in candidates:
                sig = cand.text[:120].lower()
                if sig in seen_prefixes:
                    continue
                seen_prefixes.add(sig)
                selected.append(cand)
                if len(selected) >= top_k:
                    break
            return selected
