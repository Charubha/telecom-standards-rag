"""Unit tests for tokenization, RRF fusion, metadata filtering, and hybrid search."""

from pathlib import Path

from app.embeddings import OfflineHashEmbedder
from app.ingestion import load_corpus
from app.retrieval import (
    HybridRetriever,
    LexicalOverlapReranker,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_preserves_telecom_codes():
    tokens = tokenize("Compare 3GPP TS 38.300 Rel-18 LTM and RRC_INACTIVE in FR2-2.")
    assert "38.300" in tokens
    assert "rel-18" in tokens
    assert "rrc_inactive" in tokens
    assert "fr2-2" in tokens


def test_rrf_boosts_chunks_found_by_both_retrievers():
    corpus = load_corpus(Path("data/summaries"))
    chunks = corpus[0][1]
    c0, c1, c2 = chunks[0], chunks[1], chunks[2]

    fused = reciprocal_rank_fusion([c0, c1], [c2, c0], rrf_k=60, top_k_fused=3)
    assert fused[0].chunk.chunk_id == c0.chunk_id
    assert fused[0].dense_rank == 1
    assert fused[0].bm25_rank == 2


def test_hybrid_retriever_filters_by_version(tmp_path):
    corpus = load_corpus(Path("data/summaries"))
    all_chunks = [c for _, chunks in corpus for c in chunks]

    retriever = HybridRetriever(
        qdrant_path=tmp_path / "qdrant",
        collection_name="test_telecom",
        embedder=OfflineHashEmbedder(),
        reranker=LexicalOverlapReranker(),
    )
    try:
        retriever.upsert_chunks(all_chunks)
        retriever.rebuild_bm25_index()

        hits_v18 = retriever.search(
            "What is L1/L2 Triggered Mobility LTM in Release 18?",
            doc_id="3GPP-TS-38.300",
            version="18.0.0",
            top_k_final=2,
        )
        assert hits_v18
        assert all(h.chunk.version == "18.0.0" for h in hits_v18)
        assert any("LTM" in h.chunk.text for h in hits_v18)
    finally:
        retriever.close()
