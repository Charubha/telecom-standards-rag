"""Section-aware document parsing, chunking, and incremental manifest tracking."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Optional

from app.parsers import SUPPORTED_EXTENSIONS, extract_document_text
from app.schemas import Chunk, DocumentMetadata

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
SETEXT_H1_RE = re.compile(r"^={3,}\s*$")
SETEXT_H2_RE = re.compile(r"^-{3,}\s*$")
ANNEX_HEADING_RE = re.compile(r"^Annex\s+[A-Z](?:\s*\([^)]+\))?\s*[:\-–].+$", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^Table\s+[A-Z0-9.\-]+\s*[:\-–]\s*.+$", re.IGNORECASE)
GRID_BORDER_RE = re.compile(r"^\s*\+[-=+]+\+\s*$")
GRID_HEADER_SEP_RE = re.compile(r"^\s*\+[=+]+\+\s*$")
THREE_GPP_STEM_RE = re.compile(
    r"^(\d{2})(\d{3})-([a-z])([0-9a-z])([0-9a-z])(?:_(\d+))?$", re.IGNORECASE
)
NAMESPACE_UUID = uuid.UUID("7a4b5d10-3830-4679-9abc-1234567890ef")


def _base36_digit(ch: str) -> int:
    return int(ch, 36)


def parse_3gpp_filename_metadata(stem: str) -> dict[str, str]:
    """Infer doc_id, version, release, and source from 3GPP filenames like 38300-hi0 or 36777-f00_1."""
    match = THREE_GPP_STEM_RE.match(stem.strip())
    if not match:
        return {}
    series, spec_num, rel_ch, minor_ch, edit_ch, part_num = match.groups()
    rel = _base36_digit(rel_ch)
    minor = _base36_digit(minor_ch)
    editorial = _base36_digit(edit_ch)
    doc_id = f"3GPP-TS-{series}.{spec_num}"
    if part_num:
        doc_id = f"{doc_id}-PART{part_num}"
    return {
        "doc_id": doc_id,
        "source": "3GPP",
        "version": f"{rel}.{minor}.{editorial}",
        "release": f"Rel-{rel}",
    }


def compute_sha256(text: str) -> str:
    """Return a short deterministic SHA-256 hex digest for change detection."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunk_id(doc_id: str, version: str, section_path: str, chunk_index: int) -> str:
    """Create a stable UUID string so Qdrant upserts are idempotent per chunk."""
    raw_key = f"{doc_id}::v{version}::{section_path}::{chunk_index}"
    return str(uuid.uuid5(NAMESPACE_UUID, raw_key))


def parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Parse simple key: value YAML frontmatter enclosed by --- lines."""
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw_text

    end_idx: Optional[int] = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, raw_text

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip().lower()] = value.strip().strip('"').strip("'")

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _extract_raw_text(file_path: Path, pdf_parser: str = "pymupdf4llm") -> str:
    """Read text from Markdown, TXT, PDF, or DOCX files."""
    return extract_document_text(file_path, pdf_parser=pdf_parser)


def _is_setext_heading(lines: list[str], idx: int) -> int | None:
    """Detect Setext H1 (===) or H2 (---) heading at lines[idx], avoiding table rules."""
    if idx + 1 >= len(lines):
        return None
    title = lines[idx].strip()
    underline = lines[idx + 1]
    if not title or title.startswith(("|", "+", "#", "-", ">")):
        return None
    if lines[idx].startswith("  ") or underline.startswith("  "):
        return None
    if len(title) > 140:
        return None
    if SETEXT_H1_RE.match(underline.strip()):
        return 1
    if SETEXT_H2_RE.match(underline.strip()):
        # Ensure it's not a YAML frontmatter delimiter or standalone rule after a caption.
        if TABLE_CAPTION_RE.match(title):
            return None
        return 2
    return None


def split_into_sections(body: str) -> list[tuple[str, str]]:
    """Split Markdown text into (section_path, section_text) using ATX, Setext, and Annex headings."""
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_path = "Document Overview"

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append((current_path, text))
        current_lines.clear()

    def push_heading(level: int, title: str) -> None:
        nonlocal current_path
        flush()
        # Pop headings of equal or deeper level so breadcrumbs stay accurate.
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))
        current_path = " > ".join(h_title for _, h_title in heading_stack)

    lines = body.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        match = HEADING_RE.match(line)
        if match:
            push_heading(len(match.group(1)), match.group(2).strip())
            idx += 1
            continue

        setext_level = _is_setext_heading(lines, idx)
        if setext_level is not None:
            push_heading(setext_level, line.strip())
            idx += 2
            continue

        stripped = line.strip()
        if ANNEX_HEADING_RE.match(stripped) and len(stripped) <= 140:
            push_heading(1, stripped)
            idx += 1
            continue

        current_lines.append(line)
        idx += 1

    flush()
    return sections


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def _is_grid_border(line: str) -> bool:
    return bool(GRID_BORDER_RE.match(line))


def _collapse_grid_row(row_lines: list[str]) -> str:
    """Merge multi-line wrapped Pandoc grid-table cells into one Markdown pipe row."""
    if not row_lines:
        return ""
    split_rows = []
    for line in row_lines:
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        split_rows.append([cell.strip() for cell in stripped[1:-1].split("|")])
    if not split_rows:
        return ""
    num_cols = max(len(r) for r in split_rows)
    merged = [""] * num_cols
    for row in split_rows:
        for col_idx in range(num_cols):
            part = row[col_idx] if col_idx < len(row) else ""
            if part:
                # Join LaTeX fragments tightly when inside an unclosed brace or mid-command.
                prev = merged[col_idx]
                in_open_brace = prev.count("{") > prev.count("}")
                if not prev:
                    merged[col_idx] = part
                elif (
                    in_open_brace
                    or prev.endswith(("{", "_", "\\", "^"))
                    or part.startswith(("}", "_", "^"))
                ):
                    merged[col_idx] = prev + part
                else:
                    merged[col_idx] = f"{prev} {part}"
    return "| " + " | ".join(re.sub(r"\s+", " ", c).strip() for c in merged) + " |"


def _parse_grid_table(block_lines: list[str]) -> list[str]:
    """Convert a Pandoc ASCII grid table into clean single-line Markdown table rows."""
    rows: list[str] = []
    current_row_lines: list[str] = []
    header_idx: Optional[int] = None

    for line in block_lines:
        if _is_grid_border(line):
            if current_row_lines:
                md_row = _collapse_grid_row(current_row_lines)
                if md_row:
                    rows.append(md_row)
                    if GRID_HEADER_SEP_RE.match(line) and header_idx is None:
                        header_idx = len(rows) - 1
                current_row_lines = []
        elif _is_table_line(line):
            current_row_lines.append(line)

    if current_row_lines:
        md_row = _collapse_grid_row(current_row_lines)
        if md_row:
            rows.append(md_row)

    if not rows:
        return []
    col_count = rows[0].count("|") - 1
    if col_count < 1:
        return rows
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    # Always place a Markdown separator right after row 0 so headers repeat cleanly when split.
    insert_at = (header_idx + 1) if header_idx is not None and header_idx == 0 else 1
    return [rows[0], sep, *rows[insert_at:]] if insert_at == 1 else [rows[0], sep, *rows[1:]]


def _split_oversized_table(
    table_lines: list[str], max_chars: int, caption: str = ""
) -> list[str]:
    """Split a large Markdown table into chunks while repeating caption + header + separator."""
    if len(table_lines) <= 2:
        text = "\n".join(table_lines)
        return [f"{caption}\n{text}" if caption else text]

    header = ([caption] if caption else []) + table_lines[:2]
    header_text = "\n".join(header)
    chunks: list[str] = []
    current = list(header)
    current_len = len(header_text)
    min_rows = len(header)

    for row in table_lines[2:]:
        added = len(row) + 1
        if len(current) > min_rows and current_len + added > max_chars:
            chunks.append("\n".join(current))
            current = list(header)
            current_len = len(header_text)
        current.append(row)
        current_len += added

    if len(current) > min_rows:
        chunks.append("\n".join(current))
    return chunks


def _chunk_prose(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split prose into overlapping chunks without breaking mid-word."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + max_chars, len(cleaned))
        if end < len(cleaned):
            for sep in ("\n\n", "\n", ". ", " "):
                boundary = cleaned.rfind(sep, start + max_chars // 2, end)
                if boundary != -1:
                    end = boundary + len(sep)
                    break
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break

        next_start = max(end - overlap_chars, start + 1)
        # Snap overlap start forward to the next whitespace boundary so we never cut mid-word.
        if next_start > start and next_start < len(cleaned) and not cleaned[next_start - 1].isspace():
            ws = cleaned.find(" ", next_start, end)
            if ws != -1:
                next_start = ws + 1
        start = next_start

    return chunks


def _extract_table_caption(prose_block: list[str]) -> tuple[list[str], str]:
    """Pop a trailing 'Table X.Y-Z: ...' caption line so it stays attached to the table."""
    trimmed = list(prose_block)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    if trimmed and TABLE_CAPTION_RE.match(trimmed[-1].strip()):
        caption = trimmed.pop().strip()
        return trimmed, caption
    return prose_block, ""


def chunk_section_text(
    text: str, max_chars: int = 900, overlap_chars: int = 120
) -> list[str]:
    """Split a section into overlapping chunks while keeping Markdown & Pandoc grid tables intact."""
    cleaned = text.strip()
    if not cleaned:
        return []

    lines = cleaned.splitlines()
    has_grid = any(_is_grid_border(line) for line in lines)
    has_pipe = any(_is_table_line(line) for line in lines)
    if not has_grid and not has_pipe:
        return (
            [cleaned]
            if len(cleaned) <= max_chars
            else _chunk_prose(cleaned, max_chars=max_chars, overlap_chars=overlap_chars)
        )

    if not has_grid and len(cleaned) <= max_chars:
        return [cleaned]

    # Segment into contiguous ("prose" | "grid" | "pipe") blocks.
    blocks: list[tuple[str, list[str]]] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if _is_grid_border(line):
            grid_lines = [line]
            idx += 1
            while idx < len(lines) and (_is_grid_border(lines[idx]) or _is_table_line(lines[idx])):
                grid_lines.append(lines[idx])
                idx += 1
            blocks.append(("grid", grid_lines))
        elif _is_table_line(line):
            pipe_lines = [line]
            idx += 1
            while idx < len(lines) and _is_table_line(lines[idx]):
                pipe_lines.append(lines[idx])
                idx += 1
            blocks.append(("pipe", pipe_lines))
        else:
            if blocks and blocks[-1][0] == "prose":
                blocks[-1][1].append(line)
            else:
                blocks.append(("prose", [line]))
            idx += 1

    chunks: list[str] = []
    pending_caption = ""
    for btype, block_lines in blocks:
        if btype == "prose":
            remaining, caption = _extract_table_caption(block_lines)
            pending_caption = caption
            block_text = "\n".join(remaining).strip()
            if block_text:
                chunks.extend(
                    _chunk_prose(block_text, max_chars=max_chars, overlap_chars=overlap_chars)
                )
            continue

        table_lines = _parse_grid_table(block_lines) if btype == "grid" else block_lines
        if not table_lines:
            pending_caption = ""
            continue
        table_text = "\n".join(table_lines).strip()
        full_table = f"{pending_caption}\n{table_text}" if pending_caption else table_text
        if len(full_table) <= max_chars:
            chunks.append(full_table)
        else:
            chunks.extend(
                _split_oversized_table(table_lines, max_chars=max_chars, caption=pending_caption)
            )
        pending_caption = ""

    if pending_caption:
        chunks.append(pending_caption)
    return chunks


def load_and_chunk_file(
    file_path: Path,
    max_chunk_chars: int = 900,
    chunk_overlap_chars: int = 120,
    pdf_parser: str = "pymupdf4llm",
) -> tuple[DocumentMetadata, list[Chunk]]:
    """Parse one standards document into metadata + section-aware chunks."""
    raw_text = _extract_raw_text(file_path, pdf_parser=pdf_parser)
    content_hash = compute_sha256(raw_text)
    frontmatter, body = parse_frontmatter(raw_text)
    inferred = parse_3gpp_filename_metadata(file_path.stem)

    stem_doc_id = file_path.stem.upper().replace("_", "-")
    meta = DocumentMetadata(
        doc_id=frontmatter.get("doc_id", inferred.get("doc_id", stem_doc_id)),
        title=frontmatter.get("title", file_path.stem),
        source=frontmatter.get("source", inferred.get("source", "Local Corpus")),
        version=frontmatter.get("version", inferred.get("version", "1.0")),
        release=frontmatter.get("release", inferred.get("release", "unspecified")),
        effective_date=frontmatter.get("effective_date", ""),
        file_path=str(file_path),
        content_hash=content_hash,
    )

    sections = split_into_sections(body)
    chunks: list[Chunk] = []
    global_idx = 0

    for section_path, section_text in sections:
        pieces = chunk_section_text(
            section_text,
            max_chars=max_chunk_chars,
            overlap_chars=chunk_overlap_chars,
        )
        for piece in pieces:
            # Prefix text with doc + version + section so embeddings & BM25 carry context.
            chunk_text = f"{meta.doc_id} (v{meta.version}, {meta.release}) | {section_path}\n{piece}"
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(meta.doc_id, meta.version, section_path, global_idx),
                    doc_id=meta.doc_id,
                    title=meta.title,
                    source=meta.source,
                    version=meta.version,
                    release=meta.release,
                    section_path=section_path,
                    chunk_index=global_idx,
                    text=chunk_text,
                    content_hash=compute_sha256(chunk_text),
                    file_path=str(file_path),
                )
            )
            global_idx += 1

    return meta, chunks


def load_corpus(
    corpus_dir: Path,
    max_chunk_chars: int = 900,
    chunk_overlap_chars: int = 120,
    pdf_parser: str = "pymupdf4llm",
) -> list[tuple[DocumentMetadata, list[Chunk]]]:
    """Load all supported specification files recursively (skipping README.md)."""
    results: list[tuple[DocumentMetadata, list[Chunk]]] = []
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.lower() == "readme.md":
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        results.append(
            load_and_chunk_file(
                path,
                max_chunk_chars=max_chunk_chars,
                chunk_overlap_chars=chunk_overlap_chars,
                pdf_parser=pdf_parser,
            )
        )
    return results


def doc_version_key(meta: DocumentMetadata) -> str:
    """Unique incremental-indexing key per document release version."""
    return f"{meta.doc_id}::v{meta.version}"


class IndexManifest:
    """Tracks indexed (doc_id, version) -> SHA-256 hash & chunk IDs for incremental updates."""

    def __init__(
        self,
        manifest_path: Path,
        expected_target: Optional[dict[str, object]] = None,
    ) -> None:
        self.manifest_path = manifest_path
        self.index_target: Optional[dict[str, object]] = expected_target
        self.entries: dict[str, dict] = {}
        self.load()

    def load(self) -> None:
        if not self.manifest_path.exists():
            self.entries = {}
            return

        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "_index_target" in raw and "entries" in raw:
            stored_target = raw.get("_index_target")
            raw_entries = raw.get("entries") or {}
        else:
            stored_target = None
            raw_entries = raw if isinstance(raw, dict) else {}

        if self.index_target is not None and stored_target != self.index_target:
            # Vector store, collection, or embedding config changed; treat target as unindexed.
            self.entries = {}
            return

        self.entries = raw_entries

    def save(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            {"_index_target": self.index_target, "entries": self.entries}
            if self.index_target is not None
            else self.entries
        )
        tmp_path = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, self.manifest_path)

    def classify(self, meta: DocumentMetadata, force: bool = False) -> str:
        """Return 'added', 'updated', or 'unchanged'."""
        key = doc_version_key(meta)
        existing = self.entries.get(key)
        if existing is None:
            return "added"
        if force or existing.get("content_hash") != meta.content_hash:
            return "updated"
        return "unchanged"

    def old_chunk_ids(self, meta: DocumentMetadata) -> list[str]:
        existing = self.entries.get(doc_version_key(meta))
        return list(existing.get("chunk_ids", [])) if existing else []

    def remove(self, key: str) -> Optional[dict]:
        return self.entries.pop(key, None)

    def record(self, meta: DocumentMetadata, chunk_ids: list[str]) -> None:
        self.entries[doc_version_key(meta)] = {
            "doc_id": meta.doc_id,
            "title": meta.title,
            "source": meta.source,
            "version": meta.version,
            "release": meta.release,
            "content_hash": meta.content_hash,
            "chunk_ids": chunk_ids,
            "file_path": meta.file_path,
        }
