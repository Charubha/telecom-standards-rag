"""Unit tests for Cloudflare Workers AI providers and remote Qdrant connection logic."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.embeddings import CloudflareEmbedder, OfflineHashEmbedder, build_embedder
from app.generator import ABSTENTION_MESSAGE, generate_answer, generate_with_cloudflare
from app.retrieval import HybridRetriever, LexicalOverlapReranker
from app.schemas import Chunk, RetrievedChunk


def _sample_retrieved() -> list[RetrievedChunk]:
    chunk = Chunk(
        chunk_id="00000000-0000-0000-0000-000000000001",
        doc_id="SAMSUNG-6G",
        title="6G White Paper",
        source="Samsung Research",
        version="1.0",
        release="6G",
        section_path="Page 1",
        chunk_index=0,
        text="SAMSUNG-6G (v1.0, 6G) | Page 1\nThe peak data rate requirement for 6G is 1,000 Gbps.",
        content_hash="abc123",
        file_path="data/corpus/sample.pdf",
    )
    return [RetrievedChunk(chunk=chunk, dense_rank=1, bm25_rank=1, rrf_score=0.03, rerank_score=0.8)]


def _mock_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def test_cloudflare_embedder_normalizes_vectors_and_validates_dim():
    mock_payload = {"success": True, "result": {"shape": [1, 4], "data": [[3.0, 4.0, 0.0, 0.0]]}}
    with patch("app.embeddings.httpx.post", return_value=_mock_response(mock_payload)) as post:
        embedder = build_embedder(
            backend="cloudflare",
            cloudflare_account_id="acct-123",
            cloudflare_api_token="tok-abc",
            cloudflare_model="@cf/baai/bge-base-en-v1.5",
            cloudflare_dim=4,
        )
        assert isinstance(embedder, CloudflareEmbedder)
        vecs = embedder.embed_texts(["hello 6G"])

    assert len(vecs) == 1
    assert vecs[0] == pytest.approx([0.6, 0.8, 0.0, 0.0])
    called_url = post.call_args.args[0]
    assert called_url.endswith("/accounts/acct-123/ai/run/@cf/baai/bge-base-en-v1.5")
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer tok-abc"


def test_cloudflare_embedder_raises_on_dim_mismatch():
    mock_payload = {"success": True, "result": {"shape": [1, 2], "data": [[1.0, 0.0]]}}
    with patch("app.embeddings.httpx.post", return_value=_mock_response(mock_payload)):
        embedder = CloudflareEmbedder("acct-123", "tok-abc", dimension=768)
        with pytest.raises(ValueError, match="CLOUDFLARE_EMBEDDING_DIM=2"):
            embedder.embed_texts(["hello"])


def test_generate_with_cloudflare_and_auto_routing():
    mock_payload = {
        "choices": [{"message": {"content": "6G targets 1,000 Gbps [SAMSUNG-6G v1.0 | Page 1]."}}]
    }
    with patch("app.generator.httpx.post", return_value=_mock_response(mock_payload)) as post:
        ans, abstained, citations, backend = generate_answer(
            question="What peak data rate does 6G target?",
            retrieved=_sample_retrieved(),
            llm_backend="auto",
            cloudflare_account_id="acct-123",
            cloudflare_api_token="tok-abc",
            cloudflare_model="@cf/meta/llama-3.1-8b-instruct-fast",
        )

    assert not abstained
    assert "1,000 Gbps" in ans
    assert citations
    assert backend == "cloudflare:@cf/meta/llama-3.1-8b-instruct-fast"
    called_url = post.call_args.args[0]
    assert called_url.endswith("/accounts/acct-123/ai/v1/chat/completions")


def test_generate_with_cloudflare_handles_abstain():
    mock_payload = {"choices": [{"message": {"content": "ABSTAIN"}}]}
    with patch("app.generator.httpx.post", return_value=_mock_response(mock_payload)):
        text, abstained = generate_with_cloudflare(
            question="Unrelated?",
            retrieved=_sample_retrieved(),
            account_id="acct-123",
            api_token="tok-abc",
        )
    assert abstained is True
    assert text == ABSTENTION_MESSAGE


def test_hybrid_retriever_uses_remote_qdrant_url_and_creates_payload_indexes(tmp_path: Path):
    fake_client = MagicMock()
    fake_client.get_collections.return_value = SimpleNamespace(collections=[])
    fake_client.scroll.return_value = ([], None)

    with patch("app.retrieval.QdrantClient", return_value=fake_client) as mock_cls:
        retriever = HybridRetriever(
            qdrant_path=tmp_path / "unused_local",
            collection_name="telecom_remote",
            embedder=OfflineHashEmbedder(),
            reranker=LexicalOverlapReranker(),
            qdrant_url="https://example.cloud.qdrant.io",
            qdrant_api_key="secret-key",
        )
        retriever.close()

    mock_cls.assert_called_once_with(
        url="https://example.cloud.qdrant.io",
        api_key="secret-key",
    )
    assert not (tmp_path / "unused_local").exists()
    fake_client.create_collection.assert_called_once()
    indexed_fields = [c.kwargs["field_name"] for c in fake_client.create_payload_index.call_args_list]
    assert indexed_fields == ["doc_id", "version", "release"]
