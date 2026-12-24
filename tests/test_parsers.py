"""Unit tests for layout-aware parsers (superscripts, DOCX tables, chunking)."""

from __future__ import annotations

from pathlib import Path

from docx import Document
import pytest

from app.ingestion import chunk_section_text
from app.parsers import extract_document_text, normalize_superscripts, parse_docx


def test_normalize_superscripts_and_subscripts():
    assert normalize_superscripts("10<sup>7</sup> devices") == "10^7 devices"
    assert normalize_superscripts("error rate 10<sup>\u22127</sup>.") == "error rate 10^-7."
    assert normalize_superscripts("H<sub>2</sub>O") == "H_2O"


def test_parse_docx_preserves_headings_superscripts_and_tables(tmp_path: Path):
    docx_path = tmp_path / "sample_3gpp.docx"
    doc = Document()
    doc.add_heading("5.2 Performance Requirements", level=1)

    p = doc.add_paragraph()
    p.add_run("Support about 10")
    sup = p.add_run("7")
    sup.font.superscript = True
    p.add_run(" devices/km2 with error rate 10")
    sup_minus = p.add_run("\u2212")
    sup_minus.font.superscript = True
    sup_7 = p.add_run("7")
    sup_7.font.superscript = True
    p.add_run(".")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "KPI"
    table.cell(0, 1).text = "Target"
    table.cell(1, 0).text = "Peak Rate"
    table.cell(1, 1).text = "1,000 Gbps"

    doc.save(str(docx_path))

    md = parse_docx(docx_path)
    assert "# 5.2 Performance Requirements" in md
    assert "10^7 devices/km2" in md
    assert "10^-7." in md
    assert "| KPI | Target |" in md
    assert "| --- | --- |" in md
    assert "| Peak Rate | 1,000 Gbps |" in md
    assert md.index("# 5.2 Performance Requirements") < md.index("10^7") < md.index("| KPI | Target |")


def test_parse_docx_normalizes_tabs_in_headings(tmp_path: Path):
    docx_path = tmp_path / "tab_heading.docx"
    doc = Document()
    doc.add_heading("6\tLayer 2", level=1)
    doc.add_paragraph("Body\ttext   here.")
    doc.save(str(docx_path))

    md = parse_docx(docx_path)
    assert "# 6 Layer 2" in md
    assert "\t" not in md


def test_parse_3gpp_filename_metadata():
    from app.ingestion import parse_3gpp_filename_metadata

    assert parse_3gpp_filename_metadata("38300-hi0") == {
        "doc_id": "3GPP-TS-38.300",
        "source": "3GPP",
        "version": "17.18.0",
        "release": "Rel-17",
    }
    assert parse_3gpp_filename_metadata("38300-ic0") == {
        "doc_id": "3GPP-TS-38.300",
        "source": "3GPP",
        "version": "18.12.0",
        "release": "Rel-18",
    }
    assert parse_3gpp_filename_metadata("23501-h80") == {
        "doc_id": "3GPP-TS-23.501",
        "source": "3GPP",
        "version": "17.8.0",
        "release": "Rel-17",
    }
    assert parse_3gpp_filename_metadata("The_Next_Hyper-connected_Experience_for_All") == {}


def test_chunk_section_text_repeats_markdown_table_headers():
    rows = ["| Metric | Value |", "| --- | --- |"] + [
        f"| Metric number {i} | Value {i * 10} Gbps |" for i in range(10)
    ]
    md = "\n".join(rows)
    chunks = chunk_section_text(md, max_chars=180, overlap_chars=40)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.startswith("| Metric | Value |\n| --- | --- |")


def test_chunk_section_text_overlap_does_not_start_mid_word():
    words = [f"parameter{i}" for i in range(60)]
    text = " ".join(words)
    chunks = chunk_section_text(text, max_chars=180, overlap_chars=45)
    assert len(chunks) > 2
    word_set = set(words)
    for chunk in chunks:
        first_word = chunk.split()[0]
        assert first_word in word_set


def test_invalid_pdf_parser_raises(tmp_path: Path):
    fake_pdf = tmp_path / "dummy.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="Invalid PDF_PARSER"):
        extract_document_text(fake_pdf, pdf_parser="unknown_parser")
