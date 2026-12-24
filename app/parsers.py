"""Layout-aware document parsers for PDF, DOCX, Markdown, and TXT files."""

from __future__ import annotations

import re
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx"}
SUP_TAG_RE = re.compile(r"<sup>\s*(.*?)\s*</sup>", flags=re.IGNORECASE | re.DOTALL)
SUB_TAG_RE = re.compile(r"<sub>\s*(.*?)\s*</sub>", flags=re.IGNORECASE | re.DOTALL)
MD_HEADING_LINE_RE = re.compile(r"^(#{1,4})(\s+.+)$")


def normalize_superscripts(text: str) -> str:
    """Convert HTML <sup>/<sub> tags into clean plain-text notation (e.g. 10^7, 10^-7)."""

    def _sup(match: re.Match[str]) -> str:
        inner = match.group(1).strip().replace("\u2212", "-")
        return f"^{inner}" if inner else ""

    def _sub(match: re.Match[str]) -> str:
        inner = match.group(1).strip().replace("\u2212", "-")
        return f"_{inner}" if inner else ""

    normalized = SUP_TAG_RE.sub(_sup, text)
    return SUB_TAG_RE.sub(_sub, normalized)


def _demote_headings(markdown: str) -> str:
    """Shift Markdown headings down one level so page headings stay at level 1."""
    lines: list[str] = []
    for line in markdown.splitlines():
        match = MD_HEADING_LINE_RE.match(line)
        if match:
            level = min(len(match.group(1)) + 1, 4)
            lines.append(f"{'#' * level}{match.group(2)}")
        else:
            lines.append(line)
    return "\n".join(lines)


def parse_pdf(file_path: Path, parser: str = "pymupdf4llm") -> str:
    """Extract PDF content as page-headed Markdown preserving tables and superscripts."""
    backend = parser.lower().strip()
    if backend == "pymupdf4llm":
        import pymupdf4llm

        page_chunks = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
        pages: list[str] = []
        for idx, page in enumerate(page_chunks, start=1):
            page_num = int((page.get("metadata") or {}).get("page_number") or idx)
            raw_text = (page.get("text") or "").strip()
            if not raw_text:
                continue
            cleaned = _demote_headings(normalize_superscripts(raw_text))
            pages.append(f"# Page {page_num}\n{cleaned}")
        return "\n\n".join(pages)

    if backend == "pypdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"# Page {page_num}\n{text}")
        return "\n\n".join(pages)

    raise ValueError(
        f"Invalid PDF_PARSER '{parser}'. Expected one of: pymupdf4llm, pypdf."
    )


def _render_paragraph_runs(paragraph) -> str:
    """Render a python-docx paragraph preserving merged superscript/subscript runs."""
    parts: list[str] = []
    sup_buf: list[str] = []
    sub_buf: list[str] = []

    def flush_scripts() -> None:
        if sup_buf:
            val = "".join(sup_buf).replace("\u2212", "-")
            if val.strip():
                parts.append(f"^{val.strip()}")
            sup_buf.clear()
        if sub_buf:
            val = "".join(sub_buf).replace("\u2212", "-")
            if val.strip():
                parts.append(f"_{val.strip()}")
            sub_buf.clear()

    for run in paragraph.runs:
        text = run.text
        if not text:
            continue
        if run.font.superscript:
            if sub_buf:
                flush_scripts()
            sup_buf.append(text)
        elif run.font.subscript:
            if sup_buf:
                flush_scripts()
            sub_buf.append(text)
        else:
            flush_scripts()
            parts.append(text)

    flush_scripts()
    return re.sub(r"[ \t]+", " ", "".join(parts)).strip()


def _heading_level(paragraph) -> int | None:
    """Map Word Heading styles to Markdown levels 1..4."""
    style_name = (getattr(paragraph.style, "name", "") or "").strip().lower()
    if style_name.startswith("heading "):
        suffix = style_name.split(" ", 1)[1].strip()
        if suffix.isdigit():
            return min(max(int(suffix), 1), 4)
    return None


def _table_to_markdown(table) -> str:
    """Convert a python-docx Table into a Markdown pipe table."""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [
            " ".join(_render_paragraph_runs(p) for p in cell.paragraphs).replace("|", "\\|").strip()
            for cell in row.cells
        ]
        rows.append(cells)

    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def parse_docx(file_path: Path) -> str:
    """Extract DOCX content in exact reading order preserving headings, tables, and scripts."""
    from docx import Document
    from docx.oxml.text.paragraph import CT_P
    from docx.oxml.table import CT_Tbl
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(file_path))
    blocks: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = _render_paragraph_runs(para)
            if not text:
                continue
            level = _heading_level(para)
            blocks.append(f"{'#' * level} {text}" if level else text)
        elif isinstance(child, CT_Tbl):
            md_table = _table_to_markdown(Table(child, doc))
            if md_table:
                blocks.append(md_table)

    return "\n\n".join(blocks)


def extract_document_text(file_path: Path, pdf_parser: str = "pymupdf4llm") -> str:
    """Read text from Markdown, TXT, PDF, or DOCX files."""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return parse_pdf(file_path, parser=pdf_parser)
    if suffix == ".docx":
        return parse_docx(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")
