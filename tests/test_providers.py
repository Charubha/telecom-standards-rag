"""Unit tests for Cloudflare Workers AI providers and remote Qdrant connection logic."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.cloudflare import CloudflareAPIError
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
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def test_cloudflare_embedder_normalizes_vectors_and_validates_dim():
    mock_payload = {"success": True, "result": {"shape": [1, 4], "data": [[3.0, 4.0, 0.0, 0.0]]}}
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(mock_payload)) as post:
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
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(mock_payload)):
        embedder = CloudflareEmbedder("acct-123", "tok-abc", dimension=768)
        with pytest.raises(ValueError, match="CLOUDFLARE_EMBEDDING_DIM=2"):
            embedder.embed_texts(["hello"])


def test_generate_with_cloudflare_and_auto_routing():
    mock_payload = {
        "choices": [{"message": {"content": "6G targets 1,000 Gbps [SAMSUNG-6G v1.0 | Page 1]."}}]
    }
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(mock_payload)) as post:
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
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(mock_payload)):
        text, abstained = generate_with_cloudflare(
            question="Unrelated?",
            retrieved=_sample_retrieved(),
            account_id="acct-123",
            api_token="tok-abc",
        )
    assert abstained is True
    assert text == ABSTENTION_MESSAGE

    trailing_payload = {
        "choices": [
            {
                "message": {
                    "content": "The specific states are not listed in the excerpts.\n\nABSTAIN"
                }
            }
        ]
    }
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(trailing_payload)):
        text, abstained = generate_with_cloudflare(
            question="Unrelated?",
            retrieved=_sample_retrieved(),
            account_id="acct-123",
            api_token="tok-abc",
        )
    assert abstained is True
    assert text == ABSTENTION_MESSAGE


def _mock_http_status(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = str(payload)
    return resp


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_substr"),
    [
        (401, {"errors": [{"message": "Invalid token"}]}, "authentication failed"),
        (
            410,
            {"errors": [{"message": "Model deprecated", "code": 5028}]},
            "CLOUDFLARE_MODEL",
        ),
        (429, {"errors": [{"message": "Rate limited"}]}, "rate limit"),
    ],
)
def test_cloudflare_llm_errors_return_clear_messages_without_token(
    status_code: int, payload: dict, expected_substr: str
):
    secret = "tok-super-secret"
    with patch("app.cloudflare.httpx.post", return_value=_mock_http_status(status_code, payload)):
        with pytest.raises(CloudflareAPIError) as exc_info:
            generate_with_cloudflare(
                question="What is 6G?",
                retrieved=_sample_retrieved(),
                account_id="acct-123",
                api_token=secret,
            )
    assert expected_substr in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert exc_info.value.status_code == 502


def test_cloudflare_timeout_and_connect_errors():
    secret = "tok-super-secret"
    with patch("app.cloudflare.httpx.post", side_effect=httpx.TimeoutException("slow")):
        with pytest.raises(CloudflareAPIError, match="timed out") as exc_info:
            generate_with_cloudflare(
                question="What is 6G?",
                retrieved=_sample_retrieved(),
                account_id="acct-123",
                api_token=secret,
            )
    assert exc_info.value.status_code == 504
    assert secret not in str(exc_info.value)

    with patch("app.cloudflare.httpx.post", side_effect=httpx.ConnectError("offline")):
        embedder = CloudflareEmbedder("acct-123", secret, dimension=4)
        with pytest.raises(CloudflareAPIError, match="Could not reach Cloudflare") as exc_info:
            embedder.embed_texts(["hello"])
    assert exc_info.value.status_code == 502
    assert secret not in str(exc_info.value)


def test_cloudflare_embedder_handles_success_false():
    secret = "tok-super-secret"
    payload = {"success": False, "errors": [{"message": "Quota exceeded"}]}
    with patch("app.cloudflare.httpx.post", return_value=_mock_http_status(200, payload)):
        embedder = CloudflareEmbedder("acct-123", secret, dimension=4)
        with pytest.raises(CloudflareAPIError, match="Quota exceeded"):
            embedder.embed_texts(["hello"])


def test_hybrid_retriever_rejects_vector_size_mismatch_without_deleting(tmp_path: Path):
    qdrant_dir = tmp_path / "qdrant"
    sample_chunk = _sample_retrieved()[0].chunk
    first = HybridRetriever(
        qdrant_path=qdrant_dir,
        collection_name="dim_test",
        embedder=OfflineHashEmbedder(dimension=384),
        reranker=LexicalOverlapReranker(),
    )
    first.upsert_chunks([sample_chunk])
    assert first.count_chunks() == 1
    first.close()

    with pytest.raises(ValueError, match="vector size 384.*size 768.*not deleted"):
        HybridRetriever(
            qdrant_path=qdrant_dir,
            collection_name="dim_test",
            embedder=OfflineHashEmbedder(dimension=768),
            reranker=LexicalOverlapReranker(),
        )

    # Confirm the existing collection and its data remain intact.
    check = HybridRetriever(
        qdrant_path=qdrant_dir,
        collection_name="dim_test",
        embedder=OfflineHashEmbedder(dimension=384),
        reranker=LexicalOverlapReranker(),
    )
    assert check.count_chunks() == 1
    check.close()


def test_generate_answer_returns_only_used_citations():
    chunk_1 = _sample_retrieved()[0].chunk
    chunk_2 = Chunk(
        chunk_id="00000000-0000-0000-0000-000000000002",
        doc_id="SAMSUNG-6G",
        title="6G White Paper",
        source="Samsung Research",
        version="1.0",
        release="6G",
        section_path="Page 2",
        chunk_index=1,
        text="SAMSUNG-6G (v1.0, 6G) | Page 2\nUnrelated sentence about antenna arrays.",
        content_hash="def456",
        file_path="data/corpus/sample.pdf",
    )
    retrieved = [
        RetrievedChunk(chunk=chunk_1, dense_rank=1, bm25_rank=1, rrf_score=0.03, rerank_score=0.9),
        RetrievedChunk(chunk=chunk_2, dense_rank=2, bm25_rank=2, rrf_score=0.02, rerank_score=0.5),
    ]

    # LLM cites only Page 1 -> Page 2 must not be returned.
    only_page_1 = {
        "choices": [{"message": {"content": "6G targets 1,000 Gbps [SAMSUNG-6G v1.0 | Page 1]."}}]
    }
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(only_page_1)):
        ans, abstained, citations, _ = generate_answer(
            question="What peak data rate does 6G target?",
            retrieved=retrieved,
            llm_backend="cloudflare",
            cloudflare_account_id="acct-123",
            cloudflare_api_token="tok-abc",
        )
    assert not abstained
    assert [c.label for c in citations] == [chunk_1.citation_label]
    assert chunk_1.citation_label in ans

    # LLM cites no known source -> return empty citations.
    uncited = {"choices": [{"message": {"content": "6G targets 1,000 Gbps."}}]}
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(uncited)):
        _, abstained, citations, _ = generate_answer(
            question="What peak data rate does 6G target?",
            retrieved=retrieved,
            llm_backend="cloudflare",
            cloudflare_account_id="acct-123",
            cloudflare_api_token="tok-abc",
        )
    assert not abstained
    assert citations == []

    # Extractive path returns only citations present in the answer text.
    ans_ext, abstained_ext, cit_ext, _ = generate_answer(
        question="What peak data rate does 6G target?",
        retrieved=retrieved,
        llm_backend="extractive",
    )
    assert not abstained_ext
    assert cit_ext
    assert all(c.label in ans_ext for c in cit_ext)


def test_invalid_embedding_backend_and_offline_model_name():
    assert OfflineHashEmbedder(dimension=128).model_name == "offline-hash-128"
    with pytest.raises(ValueError, match="Invalid EMBEDDING_BACKEND"):
        build_embedder(backend="typo-backend")


def test_explicit_llm_backend_missing_credentials_raises():
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        generate_answer(
            question="What is 6G?",
            retrieved=_sample_retrieved(),
            llm_backend="cloudflare",
        )
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        generate_answer(
            question="What is 6G?",
            retrieved=_sample_retrieved(),
            llm_backend="gemini",
        )
    with pytest.raises(ValueError, match="Invalid LLM_BACKEND"):
        generate_answer(
            question="What is 6G?",
            retrieved=_sample_retrieved(),
            llm_backend="unknown",
        )


def test_gemini_uses_header_key_and_masks_errors():
    from app.generator import generate_with_gemini

    secret = "gem-super-secret"
    err_resp = MagicMock()
    err_resp.status_code = 403
    with patch("app.generator.httpx.post", return_value=err_resp) as post:
        with pytest.raises(RuntimeError, match="HTTP 403") as exc_info:
            generate_with_gemini(
                question="What is 6G?",
                retrieved=_sample_retrieved(),
                api_key=secret,
            )
    assert "params" not in post.call_args.kwargs
    assert post.call_args.kwargs["headers"]["x-goog-api-key"] == secret
    assert secret not in str(exc_info.value)


def test_remote_payload_indexes_ensured_on_existing_collection(tmp_path: Path):
    fake_client = MagicMock()
    fake_client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name="telecom_remote")]
    )
    fake_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=384)))
    )
    fake_client.scroll.return_value = ([], None)

    with patch("app.retrieval.QdrantClient", return_value=fake_client):
        retriever = HybridRetriever(
            qdrant_path=tmp_path / "unused",
            collection_name="telecom_remote",
            embedder=OfflineHashEmbedder(dimension=384),
            reranker=LexicalOverlapReranker(),
            qdrant_url="https://example.cloud.qdrant.io",
            qdrant_api_key="secret-key",
        )
        retriever.close()

    fake_client.create_collection.assert_not_called()
    indexed_fields = [c.kwargs["field_name"] for c in fake_client.create_payload_index.call_args_list]
    assert indexed_fields == ["doc_id", "version", "release"]


def test_hybrid_retriever_batches_upserts(tmp_path: Path):
    base = _sample_retrieved()[0].chunk
    chunks = [
        base.model_copy(update={"chunk_id": f"00000000-0000-0000-0000-{i:012d}", "chunk_index": i})
        for i in range(5)
    ]
    retriever = HybridRetriever(
        qdrant_path=tmp_path / "qdrant",
        collection_name="batch_test",
        embedder=OfflineHashEmbedder(),
        reranker=LexicalOverlapReranker(),
    )
    with patch.object(retriever.client, "upsert", wraps=retriever.client.upsert) as spy:
        retriever.upsert_chunks(chunks, batch_size=2)
    assert spy.call_count == 3
    assert retriever.count_chunks() == 5
    retriever.close()


def test_source_id_verification_deduplicates_same_section_and_rejects_hallucinations():
    chunk_density = Chunk(
        chunk_id="00000000-0000-0000-0000-000000000010",
        doc_id="SAMSUNG-6G",
        title="6G White Paper",
        source="Samsung Research",
        version="1.0",
        release="6G",
        section_path="Page 20 > Performance Requirements",
        chunk_index=0,
        text="SAMSUNG-6G (v1.0, 6G) | Page 20 > Performance Requirements\nSupport about 10^7 devices per square kilometer.",
        content_hash="h1",
        file_path="data/corpus/sample.pdf",
    )
    chunk_latency = Chunk(
        chunk_id="00000000-0000-0000-0000-000000000011",
        doc_id="SAMSUNG-6G",
        title="6G White Paper",
        source="Samsung Research",
        version="1.0",
        release="6G",
        section_path="Page 20 > Performance Requirements",
        chunk_index=1,
        text="SAMSUNG-6G (v1.0, 6G) | Page 20 > Performance Requirements\nAir latency is less than 100 us.",
        content_hash="h2",
        file_path="data/corpus/sample.pdf",
    )
    retrieved = [
        RetrievedChunk(chunk=chunk_density, dense_rank=1, bm25_rank=1, rrf_score=0.03, rerank_score=0.99),
        RetrievedChunk(chunk=chunk_latency, dense_rank=2, bm25_rank=2, rrf_score=0.02, rerank_score=0.95),
    ]

    # Citing [S1] must return ONLY S1's snippet (no duplicate S2 from the same section).
    ok_payload = {"choices": [{"message": {"content": "6G supports about 10^7 devices/km2 [S1]."}}]}
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(ok_payload)):
        ans, abstained, citations, backend = generate_answer(
            question="What connection density should 6G support?",
            retrieved=retrieved,
            llm_backend="cloudflare",
            cloudflare_account_id="acct-123",
            cloudflare_api_token="tok-abc",
        )
    assert not abstained
    assert backend.startswith("cloudflare:")
    assert "[SAMSUNG-6G v1.0 | Page 20 > Performance Requirements]" in ans
    assert "[S1]" not in ans
    assert len(citations) == 1
    assert "10^7" in citations[0].snippet

    # Hallucinated [S99] only -> abstains with zero citations.
    bad_payload = {"choices": [{"message": {"content": "6G supports 10^9 devices/km2 [S99]."}}]}
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(bad_payload)):
        _, abstained, citations, backend = generate_answer(
            question="What connection density should 6G support?",
            retrieved=retrieved,
            llm_backend="cloudflare",
            cloudflare_account_id="acct-123",
            cloudflare_api_token="tok-abc",
        )
    assert abstained is True
    assert citations == []
    assert backend == "abstention-ungrounded"

    # Mixed valid + hallucinated [S1, S99] -> drops S99, keeps only S1.
    mixed_payload = {"choices": [{"message": {"content": "About 10^7 devices/km2 [S1, S99]."}}]}
    with patch("app.cloudflare.httpx.post", return_value=_mock_response(mixed_payload)):
        ans, abstained, citations, _ = generate_answer(
            question="What connection density should 6G support?",
            retrieved=retrieved,
            llm_backend="cloudflare",
            cloudflare_account_id="acct-123",
            cloudflare_api_token="tok-abc",
        )
    assert not abstained
    assert "[S99]" not in ans
    assert len(citations) == 1
    assert "10^7" in citations[0].snippet

    # Extractive mode returns only the exact chunk(s) whose sentences were selected.
    ans_ext, abstained_ext, cit_ext, _ = generate_answer(
        question="What connection density should 6G support?",
        retrieved=retrieved,
        llm_backend="extractive",
    )
    assert not abstained_ext
    assert "10^7" in ans_ext
    assert len(cit_ext) >= 1
    assert "10^7" in cit_ext[0].snippet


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
