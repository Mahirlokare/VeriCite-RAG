"""CLI script to run the 4-mode VeriCite ablation evaluation and save data/eval_results.json."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vericite.config import get_settings
from vericite.evaluation import run_benchmark
from vericite.pipeline import VeriCitePipeline


def main() -> None:
    settings = get_settings()
    pipeline = VeriCitePipeline(settings)
    chunk_count = pipeline.bootstrap_corpus(force_reingest=True)
    print(f"Indexed {chunk_count} chunks across {len(pipeline.retriever.list_documents())} documents.")
    print(f"Active backends: {pipeline.active_backends}")

    summary = run_benchmark(pipeline)
    print("\n=== VeriCite 4-Mode Ablation Results ===")
    header = (
        f"{'Mode':<15} {'Guard':<6} {'R@3':<7} {'R@5':<7} {'MRR':<7} "
        f"{'NDCG@5':<7} {'Faith':<7} {'Abstain':<8} {'Catch':<7} {'Mean(ms)':<9} {'p95(ms)':<9}"
    )
    print(header)
    print("-" * len(header))
    for m in summary.modes:
        print(
            f"{m.mode:<15} {str(m.guardrail_enabled):<6} "
            f"{m.recall_at_3:<7.3f} {m.recall_at_5:<7.3f} {m.mrr:<7.3f} "
            f"{m.ndcg_at_5:<7.3f} {m.faithfulness:<7.3f} {m.abstention_accuracy:<8.3f} "
            f"{m.hallucination_catch_rate:<7.3f} {m.mean_latency_ms:<9.2f} {m.p95_latency_ms:<9.2f}"
        )
    print(f"\nSaved full evaluation report to: {settings.eval_results_path}")


if __name__ == "__main__":
    main()
