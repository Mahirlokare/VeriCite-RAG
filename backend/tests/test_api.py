"""Integration tests for FastAPI endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from vericite.api import create_app
from vericite.config import Settings


def _make_client(tmp_path: Path) -> TestClient:
    project_root = Path(__file__).resolve().parents[2]
    settings = Settings(
        vericite_offline=True,
        vericite_data_dir=project_root / "data",
        vericite_storage_dir=tmp_path / "store",
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_health_and_documents_endpoints(tmp_path: Path):
    with _make_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["doc_count"] == 6
        assert body["chunk_count"] >= 12

        docs = client.get("/api/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 6

        first_id = docs.json()[0]["doc_id"]
        chunks_resp = client.get(f"/api/documents/{first_id}/chunks")
        assert chunks_resp.status_code == 200
        assert len(chunks_resp.json()) >= 1


def test_query_and_hallucination_guardrail(tmp_path: Path):
    with _make_client(tmp_path) as client:
        ok_resp = client.post(
            "/api/query",
            json={
                "query": "What is the Article 5 maximum fine under the EU AI Act?",
                "retrieval_mode": "hybrid_rerank",
                "top_k": 5,
                "enable_guardrail": True,
                "inject_hallucination": False,
            },
        )
        assert ok_resp.status_code == 200
        ok_data = ok_resp.json()
        assert not ok_data["abstained"]
        assert ok_data["supported_count"] >= 1
        assert ok_data["guarded_faithfulness"] >= 0.8

        hal_resp = client.post(
            "/api/query",
            json={
                "query": "What is the Article 5 maximum fine under the EU AI Act?",
                "retrieval_mode": "hybrid_rerank",
                "top_k": 5,
                "enable_guardrail": True,
                "inject_hallucination": True,
            },
        )
        assert hal_resp.status_code == 200
        hal_data = hal_resp.json()
        assert (hal_data["contradicted_count"] + hal_data["unsupported_count"]) >= 1
        assert hal_data["raw_faithfulness"] < 1.0


def test_upload_and_delete_document(tmp_path: Path):
    with _make_client(tmp_path) as client:
        upload = client.post(
            "/api/documents/upload",
            files={
                "file": (
                    "custom_space_policy.md",
                    b"# Orbital Debris Rule\n\nSatellites must deorbit within 5 years of mission end.\n",
                    "text/markdown",
                )
            },
        )
        assert upload.status_code == 200
        assert upload.json()["doc_id"] == "custom_space_policy"

        query = client.post(
            "/api/query",
            json={"query": "Within how many years must satellites deorbit?", "retrieval_mode": "hybrid_rerank"},
        )
        assert query.status_code == 200
        assert "5 years" in query.json()["raw_answer"]

        deleted = client.delete("/api/documents/custom_space_policy")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_doc_id"] == "custom_space_policy"
