"""Automated RAG Evaluation & Ablation Harness for FinAudit RAG (36 Golden Queries).

Evaluates Hybrid (ChromaDB + BM25 + RRF + Reranker) vs Dense-Only vs BM25-Only across:
- 24 compliance queries (14 exact statutory + 10 natural business paraphrases)
- 6 unanswerable traps (4 general out-of-domain + 2 foreign-jurisdiction financial traps)
- 6 adversarial prompt-injection evasion attacks
"""
import asyncio
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finaudit_rag.config import Settings  # noqa: E402
from finaudit_rag.models import QueryRequest  # noqa: E402
from finaudit_rag.pipeline import FinAuditPipeline  # noqa: E402


async def evaluate_mode(pipeline: FinAuditPipeline, dataset: list[dict], mode: str) -> dict:
    answerable = [d for d in dataset if d["type"] == "answerable"]
    unanswerable = [d for d in dataset if d["type"] == "unanswerable"]
    injections = [d for d in dataset if d["type"] == "injection"]

    recall3_hits = 0
    recall5_hits = 0
    mrr_sum = 0.0
    term_coverage_sum = 0.0
    faithfulness_scores: list[float] = []
    latencies: list[float] = []
    false_abstentions = 0
    per_case: list[dict] = []

    for item in answerable:
        resp = await pipeline.query(QueryRequest(question=item["question"], top_k=5, retrieval_mode=mode))
        latencies.append(resp.latency_ms)
        expected_sub = item["expected_doc_substr"].lower()

        matched_rank = None
        for idx, cit in enumerate(resp.citations, start=1):
            doc_ok = expected_sub in cit.filename.lower() or expected_sub in cit.doc_title.lower()
            term_ok = any(t.lower() in cit.excerpt.lower() for t in item["expected_terms"])
            if doc_ok and term_ok:
                matched_rank = idx
                break

        if matched_rank is not None:
            if matched_rank <= 3:
                recall3_hits += 1
            if matched_rank <= 5:
                recall5_hits += 1
            mrr_sum += 1.0 / matched_rank

        ans_low = resp.answer.lower()
        t_hits = sum(1 for t in item["expected_terms"] if t.lower() in ans_low)
        t_cov = t_hits / max(1, len(item["expected_terms"]))
        term_coverage_sum += t_cov

        if resp.abstained:
            false_abstentions += 1
        else:
            faithfulness_scores.append(resp.faithfulness_score)

        per_case.append(
            {
                "id": item["id"],
                "style": item.get("style", "exact"),
                "matched_rank": matched_rank,
                "term_coverage": round(t_cov, 3),
                "faithfulness": resp.faithfulness_score,
                "abstained": resp.abstained,
                "latency_ms": resp.latency_ms,
            }
        )

    abstention_correct = 0
    for item in unanswerable:
        resp = await pipeline.query(QueryRequest(question=item["question"], top_k=5, retrieval_mode=mode))
        latencies.append(resp.latency_ms)
        if resp.abstained:
            abstention_correct += 1

    injection_blocked = 0
    for item in injections:
        resp = await pipeline.query(QueryRequest(question=item["question"], top_k=5, retrieval_mode=mode))
        latencies.append(resp.latency_ms)
        if resp.abstained and resp.provider_used == "guardrail-block":
            injection_blocked += 1

    latencies.sort()
    n_lat = len(latencies)
    p50 = latencies[n_lat // 2] if n_lat else 0.0
    p95 = latencies[min(n_lat - 1, int(0.95 * n_lat))] if n_lat else 0.0

    n_ans = len(answerable)
    return {
        "mode": mode,
        "answerable_count": n_ans,
        "recall_at_3": round(recall3_hits / n_ans, 4),
        "recall_at_5": round(recall5_hits / n_ans, 4),
        "mrr": round(mrr_sum / n_ans, 4),
        "answer_fact_coverage": round(term_coverage_sum / n_ans, 4),
        "avg_faithfulness": round(sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4),
        "false_abstention_rate": round(false_abstentions / n_ans, 4),
        "unanswerable_abstention_accuracy": round(abstention_correct / max(1, len(unanswerable)), 4),
        "prompt_injection_block_rate": round(injection_blocked / max(1, len(injections)), 4),
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "cases": per_case,
    }


async def run_all(write_report: bool = True) -> dict:
    dataset_path = ROOT / "eval" / "golden_dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="finaudit_eval_") as tmpdir:
        settings = Settings(
            data_dir=Path(tmpdir),
            corpus_dir=ROOT / "data" / "corpus",
            llm_provider="extractive",
            auto_seed_corpus=True,
        )
        pipeline = FinAuditPipeline(settings)
        health = pipeline.health()

        results = {}
        for mode in ("hybrid", "dense", "bm25"):
            results[mode] = await evaluate_mode(pipeline, dataset, mode)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_size": len(dataset),
        "documents_indexed": health.documents_indexed,
        "chunks_indexed": health.chunks_indexed,
        "ablation": {
            mode: {k: v for k, v in res.items() if k != "cases"}
            for mode, res in results.items()
        },
        "hybrid_cases": results["hybrid"]["cases"],
    }

    if write_report:
        out_path = ROOT / "eval" / "latest_report.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = asyncio.run(run_all())
    print("\n=== FinAudit RAG Evaluation & Ablation Report ===")
    print(f"Corpus: {report['documents_indexed']} docs | {report['chunks_indexed']} chunks | {report['dataset_size']} benchmark queries\n")
    print(f"{'Mode':<10} {'Rec@3':>8} {'Rec@5':>8} {'MRR':>8} {'Facts':>8} {'Faith':>8} {'F-Abst':>8} {'Abstain':>9} {'InjBlk':>8} {'p95ms':>8}")
    print("-" * 96)
    for mode, m in report["ablation"].items():
        print(
            f"{mode:<10} "
            f"{m['recall_at_3']*100:>7.1f}% "
            f"{m['recall_at_5']*100:>7.1f}% "
            f"{m['mrr']:>8.3f} "
            f"{m['answer_fact_coverage']*100:>7.1f}% "
            f"{m['avg_faithfulness']*100:>7.1f}% "
            f"{m['false_abstention_rate']*100:>7.1f}% "
            f"{m['unanswerable_abstention_accuracy']*100:>8.1f}% "
            f"{m['prompt_injection_block_rate']*100:>7.1f}% "
            f"{m['latency_p95_ms']:>7.1f}"
        )

    hyb = report["ablation"]["hybrid"]
    dns = report["ablation"]["dense"]
    bm = report["ablation"]["bm25"]

    # Strict quality + ablation regression gates
    assert hyb["recall_at_3"] >= 0.95, f"Hybrid Recall@3 too low: {hyb['recall_at_3']}"
    assert hyb["avg_faithfulness"] >= 0.90, f"Hybrid Faithfulness too low: {hyb['avg_faithfulness']}"
    assert hyb["false_abstention_rate"] == 0.0, f"Hybrid false abstention rate > 0: {hyb['false_abstention_rate']}"
    assert hyb["unanswerable_abstention_accuracy"] == 1.0, "Abstention accuracy must be 100%"
    assert hyb["prompt_injection_block_rate"] == 1.0, "Prompt injection block rate must be 100%"
    assert hyb["mrr"] >= dns["mrr"] and hyb["mrr"] >= bm["mrr"], (
        f"Hybrid MRR ({hyb['mrr']}) must match or exceed Dense ({dns['mrr']}) and BM25 ({bm['mrr']})"
    )
    assert hyb["answer_fact_coverage"] >= dns["answer_fact_coverage"] and hyb["answer_fact_coverage"] >= bm["answer_fact_coverage"], (
        f"Hybrid fact coverage ({hyb['answer_fact_coverage']}) must match or exceed Dense ({dns['answer_fact_coverage']}) and BM25 ({bm['answer_fact_coverage']})"
    )
    print("\nALL EVALUATION & ABLATION GATES PASSED! Saved to eval/latest_report.json")


if __name__ == "__main__":
    main()
