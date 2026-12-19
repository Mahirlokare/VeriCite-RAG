"""Automated IR & RAG evaluation harness across BM25, Dense, Hybrid RRF, and Hybrid+Rerank."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .pipeline import VeriCitePipeline
from .schemas import (
    EvalQueryResult,
    EvalSummary,
    ModeEvalMetrics,
    QueryRequest,
    RetrievalMode,
)


def compute_recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Fraction of expected ground-truth documents appearing in top-k unique retrieved doc_ids."""
    if not expected_doc_ids:
        return 1.0
    top_k_docs = set(retrieved_doc_ids[:k])
    hits = sum(1 for doc_id in expected_doc_ids if doc_id in top_k_docs)
    return hits / len(expected_doc_ids)


def compute_reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """1 / rank of the first relevant document in retrieved_doc_ids (deduplicated preserving order)."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    seen: set[str] = set()
    unique_order: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_order.append(doc_id)
    for idx, doc_id in enumerate(unique_order, start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def compute_ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    """Binary-relevance NDCG@k over unique ranked documents."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    seen: set[str] = set()
    unique_order: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_order.append(doc_id)

    dcg = 0.0
    for idx, doc_id in enumerate(unique_order[:k], start=1):
        rel = 1.0 if doc_id in expected else 0.0
        if rel > 0:
            dcg += rel / math.log2(idx + 1)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def load_benchmark(benchmark_path: Path) -> list[dict[str, Any]]:
    """Load JSON benchmark queries from disk."""
    return json.loads(benchmark_path.read_text(encoding="utf-8"))


def run_benchmark(
    pipeline: VeriCitePipeline,
    benchmark_path: Path | None = None,
    save_path: Path | None = None,
) -> EvalSummary:
    """Run all benchmark queries across all 4 retrieval modes and persist EvalSummary."""
    b_path = benchmark_path or pipeline.settings.benchmark_path
    out_path = save_path or pipeline.settings.eval_results_path
    queries = load_benchmark(b_path)

    modes_config: list[tuple[RetrievalMode, bool]] = [
        ("bm25", False),
        ("dense", False),
        ("hybrid", False),
        ("hybrid_rerank", True),
    ]

    mode_summaries: list[ModeEvalMetrics] = []
    best_mode_per_query: list[EvalQueryResult] = []

    for mode, guardrail_enabled in modes_config:
        r3_list: list[float] = []
        r5_list: list[float] = []
        mrr_list: list[float] = []
        ndcg_list: list[float] = []
        faithfulness_list: list[float] = []
        abstention_correct_list: list[float] = []
        catch_flags: list[float] = []
        latencies: list[float] = []
        query_records: list[EvalQueryResult] = []

        for item in queries:
            expected_docs: list[str] = item.get("expected_doc_ids", [])
            answerable: bool = bool(item.get("answerable", True))
            injected_contradiction: str | None = item.get("injected_contradiction")

            resp = pipeline.run(
                QueryRequest(
                    query=item["question"],
                    retrieval_mode=mode,
                    top_k=5,
                    enable_guardrail=guardrail_enabled,
                    llm_backend="extractive",
                    inject_hallucination=False,
                ),
                record_history=False,
            )

            retrieved_docs = [ev.chunk.doc_id for ev in resp.evidence]
            latencies.append(resp.latency.total_ms)

            if answerable:
                r3 = compute_recall_at_k(retrieved_docs, expected_docs, 3)
                r5 = compute_recall_at_k(retrieved_docs, expected_docs, 5)
                rr = compute_reciprocal_rank(retrieved_docs, expected_docs)
                ndcg = compute_ndcg_at_k(retrieved_docs, expected_docs, 5)
                r3_list.append(r3)
                r5_list.append(r5)
                mrr_list.append(rr)
                ndcg_list.append(ndcg)
                # Faithfulness on answerable queries (using raw vs guarded depending on mode)
                faith_val = resp.guarded_faithfulness if guardrail_enabled else resp.raw_faithfulness
                faithfulness_list.append(faith_val)
                abstention_correct_list.append(0.0 if resp.abstained else 1.0)
            else:
                r3, r5, rr, ndcg = 1.0, 1.0, 1.0, 1.0
                faith_val = 1.0 if resp.abstained else resp.guarded_faithfulness
                abstention_correct_list.append(1.0 if resp.abstained else 0.0)

            # Evaluate adversarial contradiction detection on synthetic contradictory claim
            caught: bool | None = None
            if injected_contradiction:
                adv_claims = pipeline.verifier.verify_claims(
                    f"{injected_contradiction} [1]",
                    resp.evidence,
                )
                caught = any(c.verdict in {"CONTRADICTED", "UNSUPPORTED"} for c in adv_claims)
                catch_flags.append(1.0 if caught else 0.0)

            # Also verify demo hallucination injection catch rate across first 5 answerable queries
            if not injected_contradiction and answerable and len(catch_flags) < 8:
                hal_answer = pipeline.generator.inject_demo_hallucination(
                    resp.raw_answer, resp.evidence
                )
                hal_claims = pipeline.verifier.verify_claims(hal_answer, resp.evidence)
                hal_caught = any(c.verdict in {"CONTRADICTED", "UNSUPPORTED"} for c in hal_claims)
                catch_flags.append(1.0 if hal_caught else 0.0)

            query_records.append(
                EvalQueryResult(
                    id=item["id"],
                    question=item["question"],
                    category=item.get("category", "factual"),
                    answerable=answerable,
                    recall_at_3=round(r3, 4),
                    recall_at_5=round(r5, 4),
                    reciprocal_rank=round(rr, 4),
                    ndcg_at_5=round(ndcg, 4),
                    faithfulness=round(faith_val, 4),
                    abstained=resp.abstained,
                    contradiction_caught=caught,
                    latency_ms=round(resp.latency.total_ms, 2),
                )
            )

        mean_lat = float(np.mean(latencies)) if latencies else 0.0
        p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0

        mode_summaries.append(
            ModeEvalMetrics(
                mode=mode,
                guardrail_enabled=guardrail_enabled,
                num_queries=len(queries),
                recall_at_3=round(float(np.mean(r3_list)) if r3_list else 0.0, 4),
                recall_at_5=round(float(np.mean(r5_list)) if r5_list else 0.0, 4),
                mrr=round(float(np.mean(mrr_list)) if mrr_list else 0.0, 4),
                ndcg_at_5=round(float(np.mean(ndcg_list)) if ndcg_list else 0.0, 4),
                faithfulness=round(float(np.mean(faithfulness_list)) if faithfulness_list else 0.0, 4),
                abstention_accuracy=round(
                    float(np.mean(abstention_correct_list)) if abstention_correct_list else 0.0, 4
                ),
                hallucination_catch_rate=round(
                    float(np.mean(catch_flags)) if catch_flags else 0.0, 4
                ),
                mean_latency_ms=round(mean_lat, 2),
                p95_latency_ms=round(p95_lat, 2),
            )
        )

        if mode == "hybrid_rerank":
            best_mode_per_query = query_records

    summary = EvalSummary(
        generated_at=datetime.now(timezone.utc).isoformat(),
        corpus_doc_count=len(pipeline.retriever.list_documents()),
        corpus_chunk_count=len(pipeline.retriever.chunks),
        benchmark_size=len(queries),
        backends=pipeline.active_backends,
        modes=mode_summaries,
        per_query_best_mode=best_mode_per_query,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary
