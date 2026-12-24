"""Unit tests for section-aware ingestion, versioning, and incremental manifest."""

from pathlib import Path
from app.ingestion import (
    IndexManifest,
    chunk_section_text,
    doc_version_key,
    load_corpus,
    parse_frontmatter,
    split_into_sections,
)


def test_parse_frontmatter_extracts_metadata_and_body():
    raw = '---\ndoc_id: 3GPP-TS-38.300\nversion: "17.4.0"\n---\n# 1. Scope\nHello NR.'
    meta, body = parse_frontmatter(raw)
    assert meta["doc_id"] == "3GPP-TS-38.300"
    assert meta["version"] == "17.4.0"
    assert body.startswith("# 1. Scope")


def test_split_into_sections_tracks_breadcrumbs():
    md = "# 2. NG-RAN\nIntro text.\n## 2.1 Nodes\ngNB connects via Xn.\n## 2.2 Split\nF1 interface."
    sections = split_into_sections(md)
    assert [path for path, _ in sections] == [
        "2. NG-RAN",
        "2. NG-RAN > 2.1 Nodes",
        "2. NG-RAN > 2.2 Split",
    ]


def test_chunk_section_text_adds_overlap_when_long():
    text = " ".join([f"sentence{i}." for i in range(150)])
    pieces = chunk_section_text(text, max_chars=300, overlap_chars=60)
    assert len(pieces) > 2
    assert all(len(p) <= 300 for p in pieces)


def test_corpus_loads_both_v17_and_v18_with_distinct_keys():
    corpus = load_corpus(Path("data/summaries"))
    keys = {doc_version_key(meta) for meta, _ in corpus}
    assert "3GPP-TS-38.300::v17.4.0" in keys
    assert "3GPP-TS-38.300::v18.0.0" in keys
    assert len(corpus) == 6


def test_index_manifest_incremental_status(tmp_path):
    manifest = IndexManifest(tmp_path / "manifest.json")
    corpus = load_corpus(Path("data/summaries"))
    meta, chunks = corpus[0]

    assert manifest.classify(meta) == "added"
    manifest.record(meta, [c.chunk_id for c in chunks])
    manifest.save()

    reloaded = IndexManifest(tmp_path / "manifest.json")
    assert reloaded.classify(meta) == "unchanged"
    assert reloaded.classify(meta, force=True) == "updated"

    modified = meta.model_copy(update={"content_hash": "deadbeef"})
    assert reloaded.classify(modified) == "updated"


def test_index_manifest_resets_when_target_changes(tmp_path):
    target_a = {
        "qdrant_target": str((tmp_path / "qdrant").resolve()),
        "collection": "col_a",
        "embedding_backend": "local",
        "embedding_model": "model-a",
        "embedding_dim": 384,
    }
    manifest_path = tmp_path / "manifest.json"
    corpus = load_corpus(Path("data/summaries"))
    meta, chunks = corpus[0]

    manifest = IndexManifest(manifest_path, expected_target=target_a)
    manifest.record(meta, [c.chunk_id for c in chunks])
    manifest.save()

    reloaded_same = IndexManifest(manifest_path, expected_target=target_a)
    assert reloaded_same.classify(meta) == "unchanged"

    for field, new_val in [
        ("qdrant_target", "https://remote.example.io"),
        ("collection", "col_b"),
        ("embedding_backend", "cloudflare"),
        ("embedding_model", "model-b"),
        ("embedding_dim", 768),
    ]:
        changed = {**target_a, field: new_val}
        reloaded_changed = IndexManifest(manifest_path, expected_target=changed)
        assert reloaded_changed.entries == {}
        assert reloaded_changed.classify(meta) == "added"


def test_index_manifest_handles_legacy_flat_format(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    corpus = load_corpus(Path("data/summaries"))
    meta, chunks = corpus[0]

    legacy = IndexManifest(manifest_path)
    legacy.record(meta, [c.chunk_id for c in chunks])
    legacy.save()

    target = {
        "qdrant_target": str((tmp_path / "qdrant").resolve()),
        "collection": "col_a",
        "embedding_backend": "offline",
        "embedding_model": "offline-hash-384",
        "embedding_dim": 384,
    }
    reloaded = IndexManifest(manifest_path, expected_target=target)
    assert reloaded.entries == {}
    assert reloaded.classify(meta) == "added"


def test_manifest_atomic_save_leaves_no_tmp_file(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    corpus = load_corpus(Path("data/summaries"))
    meta, chunks = corpus[0]

    manifest = IndexManifest(manifest_path)
    manifest.record(meta, [c.chunk_id for c in chunks])
    manifest.save()

    assert manifest_path.exists()
    assert not manifest_path.with_suffix(".json.tmp").exists()
