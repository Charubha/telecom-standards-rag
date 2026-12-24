"""End-to-end API tests using FastAPI TestClient and isolated local storage."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        corpus_dir=Path("data/summaries"),
        qdrant_path=tmp_path / "qdrant",
        index_manifest_path=tmp_path / "manifest.json",
        use_offline_embedder=True,
        llm_backend="extractive",
        min_rerank_score=0.25,
    )


def test_ingest_incremental_and_query_flow(tmp_path: Path):
    app = create_app(_make_test_settings(tmp_path))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["indexed_chunks"] == 0

        # First ingest indexes all 6 versioned specification summaries.
        first = client.post("/ingest", json={})
        assert first.status_code == 200
        first_data = first.json()
        assert len(first_data["added"]) == 6
        assert first_data["skipped_unchanged"] == []
        assert first_data["total_chunks_indexed"] > 0

        # Second ingest skips every unchanged file!
        second = client.post("/ingest", json={})
        assert second.status_code == 200
        second_data = second.json()
        assert second_data["added"] == []
        assert len(second_data["skipped_unchanged"]) == 6
        assert second_data["total_chunks_indexed"] == 0

        docs = client.get("/documents").json()
        assert docs["count"] == 6

        # Supported question returns grounded citations.
        ans = client.post(
            "/query",
            json={"question": "What are the three RRC states defined in NR TS 38.331?"},
        )
        assert ans.status_code == 200
        data = ans.json()
        assert data["abstained"] is False
        assert data["citations"]
        assert "RRC_INACTIVE" in data["answer"]
        assert "[" in data["answer"] and "]" in data["answer"]
        assert data["latency_ms"] >= 0

        # Out-of-scope question triggers abstention.
        unsupported = client.post(
            "/query",
            json={"question": "What is the best recipe for baking chocolate brownies?"},
        )
        assert unsupported.status_code == 200
        u_data = unsupported.json()
        assert u_data["abstained"] is True
        assert u_data["citations"] == []
