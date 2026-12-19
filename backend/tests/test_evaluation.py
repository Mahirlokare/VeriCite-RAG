"""Tests for IR metric calculations and automated evaluation runner."""

from pathlib import Path

from vericite.config import Settings
from vericite.evaluation import (
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    run_benchmark,
)
from vericite.pipeline import VeriCitePipeline


def test_ir_metrics_math():
    retrieved = ["doc_b", "doc_a", "doc_a", "doc_c", "doc_d"]
    expected = ["doc_a", "doc_c"]

    assert compute_recall_at_k(retrieved, expected, 1) == 0.0
    assert compute_recall_at_k(retrieved, expected, 3) == 0.5
    assert compute_recall_at_k(retrieved, expected, 5) == 1.0
    assert compute_reciprocal_rank(retrieved, expected) == 0.5
    ndcg = compute_ndcg_at_k(retrieved, expected, 5)
    assert 0.6 < ndcg < 1.0


def test_benchmark_runs_on_sample_corpus(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[2]
    settings = Settings(
        vericite_offline=True,
        vericite_data_dir=project_root / "data",
        vericite_storage_dir=tmp_path / "index_store",
    )
    pipeline = VeriCitePipeline(settings)
    pipeline.bootstrap_corpus(force_reingest=True)

    out_file = tmp_path / "eval_out.json"
    summary = run_benchmark(
        pipeline=pipeline,
        benchmark_path=project_root / "data" / "eval_benchmark.json",
        save_path=out_file,
    )

    assert out_file.exists()
    assert summary.benchmark_size == 30
    assert len(summary.modes) == 4
    best = next(m for m in summary.modes if m.mode == "hybrid_rerank")
    assert best.recall_at_5 >= 0.85
    assert best.faithfulness >= 0.85
    assert best.hallucination_catch_rate >= 0.80
