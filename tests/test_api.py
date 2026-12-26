"""End-to-end API tests using FastAPI TestClient and isolated local storage."""

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.cloudflare import CloudflareAPIError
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
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Standards — Research Assistant" in ui.text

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


def test_switching_collection_reindexes_and_does_not_skip(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    qdrant_path = tmp_path / "qdrant"

    cfg_a = Settings(
        corpus_dir=Path("data/summaries"),
        qdrant_path=qdrant_path,
        qdrant_collection="col_first",
        index_manifest_path=manifest_path,
        use_offline_embedder=True,
        llm_backend="extractive",
    )
    with TestClient(create_app(cfg_a)) as client_a:
        res_a = client_a.post("/ingest", json={}).json()
        assert len(res_a["added"]) == 6
        assert res_a["skipped_unchanged"] == []

    # Switching collection with the same manifest file must index again and not show stale docs.
    cfg_b = cfg_a.model_copy(update={"qdrant_collection": "col_second"})
    with TestClient(create_app(cfg_b)) as client_b:
        assert client_b.get("/documents").json()["count"] == 0
        res_b = client_b.post("/ingest", json={}).json()
        assert len(res_b["added"]) == 6
        assert res_b["skipped_unchanged"] == []
        assert res_b["total_chunks_in_store"] > 0


def test_cloudflare_errors_return_clean_http_response(tmp_path: Path):
    cfg = _make_test_settings(tmp_path).model_copy(
        update={
            "llm_backend": "cloudflare",
            "cloudflare_account_id": "acct-123",
            "cloudflare_api_token": "tok-abc",
        }
    )
    with TestClient(create_app(cfg)) as client:
        assert client.post("/ingest", json={}).status_code == 200

        with patch(
            "app.generator.post_cloudflare_json",
            side_effect=CloudflareAPIError("Cloudflare timed out.", status_code=504),
        ):
            resp = client.post(
                "/query",
                json={"question": "What are the three RRC states defined in NR TS 38.331?"},
            )
            assert resp.status_code == 504
            assert resp.json() == {"detail": "Cloudflare timed out."}

        with patch(
            "app.generator.post_cloudflare_json",
            side_effect=CloudflareAPIError("Cloudflare authentication failed.", status_code=502),
        ):
            resp = client.post(
                "/query",
                json={"question": "What are the three RRC states defined in NR TS 38.331?"},
            )
            assert resp.status_code == 502
            assert resp.json() == {"detail": "Cloudflare authentication failed."}


def test_ingest_rejects_folder_outside_corpus_dir(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    shutil.copy(Path("data/summaries/ts_38_300_v17.md"), corpus_dir / "ts_38_300_v17.md")

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    valid_sub = corpus_dir / "sub"
    valid_sub.mkdir()
    shutil.copy(Path("data/summaries/ts_38_331_v17.md"), valid_sub / "ts_38_331_v17.md")

    cfg = _make_test_settings(tmp_path).model_copy(update={"corpus_dir": corpus_dir})
    with TestClient(create_app(cfg)) as client:
        # Root ingest is recursive, so both parent and nested docs are indexed.
        assert client.post("/ingest", json={}).status_code == 200
        assert client.get("/documents").json()["count"] == 2

        # Absolute folder outside corpus_dir is rejected.
        bad_abs = client.post("/ingest", json={"corpus_dir": str(outside_dir)})
        assert bad_abs.status_code == 400

        # Traversal escaping corpus_dir is rejected.
        bad_rel = client.post("/ingest", json={"corpus_dir": str(corpus_dir / ".." / "outside")})
        assert bad_rel.status_code == 400

        # Missing folder inside corpus_dir still returns 404.
        missing_sub = client.post("/ingest", json={"corpus_dir": str(corpus_dir / "missing")})
        assert missing_sub.status_code == 404

        # Valid subfolder inside corpus_dir is allowed and does not prune parent docs.
        ok_sub = client.post("/ingest", json={"corpus_dir": str(valid_sub)})
        assert ok_sub.status_code == 200
        assert ok_sub.json()["removed"] == []
        assert client.get("/documents").json()["count"] == 2


def test_ingest_requires_api_key_when_configured(tmp_path: Path):
    cfg = _make_test_settings(tmp_path).model_copy(update={"ingest_api_key": "dev-secret-key"})
    with TestClient(create_app(cfg)) as client:
        assert client.post("/ingest", json={}).status_code == 401
        assert (
            client.post("/ingest", json={}, headers={"X-API-Key": "wrong-key"}).status_code == 401
        )
        ok = client.post("/ingest", json={}, headers={"X-API-Key": "dev-secret-key"})
        assert ok.status_code == 200


def test_ingest_prunes_removed_document_and_keeps_data_on_errors(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    doc_a = corpus_dir / "ts_38_300_v17.md"
    doc_b = corpus_dir / "ts_38_331_v17.md"
    shutil.copy(Path("data/summaries/ts_38_300_v17.md"), doc_a)
    shutil.copy(Path("data/summaries/ts_38_331_v17.md"), doc_b)

    cfg = _make_test_settings(tmp_path).model_copy(update={"corpus_dir": corpus_dir})
    with TestClient(create_app(cfg)) as client:
        first = client.post("/ingest", json={}).json()
        assert len(first["added"]) == 2
        assert first["removed"] == []
        initial_chunks = first["total_chunks_in_store"]

        # Remove one document -> its chunks and manifest entry are removed.
        doc_b.unlink()
        after_remove = client.post("/ingest", json={}).json()
        assert after_remove["removed"] == ["3GPP-TS-38.331 v17.5.0"]
        assert client.get("/documents").json()["count"] == 1
        remaining_chunks = after_remove["total_chunks_in_store"]
        assert 0 < remaining_chunks < initial_chunks

        # Empty corpus folder -> never delete anything.
        doc_a.unlink()
        after_empty = client.post("/ingest", json={}).json()
        assert after_empty["removed"] == []
        assert client.get("/documents").json()["count"] == 1
        assert after_empty["total_chunks_in_store"] == remaining_chunks

        # Missing corpus folder -> 404, never delete anything.
        corpus_dir.rmdir()
        assert client.post("/ingest", json={}).status_code == 404
        assert client.get("/documents").json()["count"] == 1
        assert client.get("/health").json()["indexed_chunks"] == remaining_chunks

        # Partial load failure (one valid file + one unreadable file) -> never delete anything.
        corpus_dir.mkdir()
        shutil.copy(Path("data/summaries/ts_38_300_v17.md"), doc_a)
        (corpus_dir / "corrupt.md").write_bytes(b"\xff\xfe\x00\x00")
        with pytest.raises(UnicodeDecodeError):
            client.post("/ingest", json={})
        assert client.get("/documents").json()["count"] == 1
        assert client.get("/health").json()["indexed_chunks"] == remaining_chunks
