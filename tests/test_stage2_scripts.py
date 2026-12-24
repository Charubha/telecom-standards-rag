"""Unit tests for Stage 2 dataset downloader and benchmark normalization helpers."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from scripts.build_benchmark_set import REQUIRED_FIELDS, build_benchmark
from scripts.download_datasets import extract_docx_from_zip, select_latest_spec_zip


def test_select_latest_spec_zip_picks_highest_release_archive():
    html = """
    <a href="38300-h60.zip">38300-h60.zip</a>
    <a href="38300-h80.zip">38300-h80.zip</a>
    <a href="38300-i20.zip">38300-i20.zip</a>
    """
    assert select_latest_spec_zip(html, "38.300", "17") == "38300-h80.zip"
    assert select_latest_spec_zip(html, "38.300", "18") == "38300-i20.zip"
    assert select_latest_spec_zip(html, "38.300", "19") is None


def test_extract_docx_from_zip_extracts_docx_only_safely(tmp_path: Path):
    zip_path = tmp_path / "38300-h80.zip"
    dest = tmp_path / "out"
    dest.mkdir()
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("nested/38300-h80.docx", b"fake-docx-bytes")
        zf.writestr("notes.txt", b"ignore me")

    extracted = extract_docx_from_zip(zip_path, dest)
    assert [p.name for p in extracted] == ["38300-h80.docx"]
    assert (dest / "38300-h80.docx").read_bytes() == b"fake-docx-bytes"
    assert not (dest / "notes.txt").exists()


def test_build_benchmark_writes_valid_schema_and_rejects_duplicates(tmp_path: Path):
    out = tmp_path / "telecom_eval_v1.jsonl"
    summary = build_benchmark([], out)
    assert summary["total"] == summary["answerable"] + summary["unanswerable"]
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == summary["total"]
    assert all(REQUIRED_FIELDS.issubset(r.keys()) for r in rows)

    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(
        json.dumps({"id": "s6g_001", "question": "Duplicate question?"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate benchmark ID"):
        build_benchmark([dup_file], tmp_path / "bad.jsonl")
