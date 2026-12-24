"""Section-aware document parsing, chunking, and incremental manifest tracking."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Optional

from app.schemas import Chunk, DocumentMetadata

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
NAMESPACE_UUID = uuid.UUID("7a4b5d10-3830-4679-9abc-1234567890ef")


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


def _extract_raw_text(file_path: Path) -> str:
    """Read text from Markdown, TXT, or PDF files."""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8")

    if suffix == ".pdf":
        from pypdf import PdfReader  # lazy import keeps pure-text tests lightweight

        reader = PdfReader(str(file_path))
        pages: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"# Page {page_num}\n{text}")
        return "\n\n".join(pages)

    raise ValueError(f"Unsupported file type: {suffix}")


def split_into_sections(body: str) -> list[tuple[str, str]]:
    """Split Markdown text into (section_path, section_text) pairs using headings."""
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_path = "Document Overview"

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append((current_path, text))
        current_lines.clear()

    for line in body.splitlines():
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            # Pop headings of equal or deeper level so breadcrumbs stay accurate.
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_path = " > ".join(h_title for _, h_title in heading_stack)
        else:
            current_lines.append(line)

    flush()
    return sections


def chunk_section_text(
    text: str, max_chars: int = 900, overlap_chars: int = 120
) -> list[str]:
    """Split a long section into overlapping chunks without breaking mid-word."""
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
            # Prefer breaking on a paragraph or sentence boundary.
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
        start = max(end - overlap_chars, start + 1)

    return chunks


def load_and_chunk_file(
    file_path: Path,
    max_chunk_chars: int = 900,
    chunk_overlap_chars: int = 120,
) -> tuple[DocumentMetadata, list[Chunk]]:
    """Parse one standards document into metadata + section-aware chunks."""
    raw_text = _extract_raw_text(file_path)
    content_hash = compute_sha256(raw_text)
    frontmatter, body = parse_frontmatter(raw_text)

    stem_doc_id = file_path.stem.upper().replace("_", "-")
    meta = DocumentMetadata(
        doc_id=frontmatter.get("doc_id", stem_doc_id),
        title=frontmatter.get("title", file_path.stem),
        source=frontmatter.get("source", "Local Corpus"),
        version=frontmatter.get("version", "1.0"),
        release=frontmatter.get("release", "unspecified"),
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
) -> list[tuple[DocumentMetadata, list[Chunk]]]:
    """Load all supported specification files (skipping README.md)."""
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
