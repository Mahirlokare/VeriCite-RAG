"""Document ingestion and structure-aware chunking for PDF, Markdown, and TXT files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from .schemas import DocumentChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def slugify_doc_id(filename: str) -> str:
    """Derive a clean, deterministic doc_id from a filename stem."""
    stem = Path(filename).stem.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    if cleaned:
        return cleaned
    return hashlib.sha1(filename.encode("utf-8")).hexdigest()[:10]


def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences while avoiding common abbreviation breaks."""
    protected = text
    for abbr in ("Dr.", "Mr.", "Ms.", "e.g.", "i.e.", "vs.", "U.S.", "et al.", "Fig.", "No."):
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))
    parts = _SENTENCE_SPLIT_RE.split(protected.strip())
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _extract_markdown_sections(raw_text: str, default_title: str) -> tuple[str, list[tuple[str, int | None, str]]]:
    """Parse markdown headings into (section_name, page=None, text) blocks."""
    lines = raw_text.splitlines()
    title = default_title
    current_section = "Overview"
    buffer: list[str] = []
    sections: list[tuple[str, int | None, str]] = []

    for line in lines:
        match = _HEADING_RE.match(line.strip())
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1 and title == default_title:
                title = heading
            if buffer:
                block = "\n".join(buffer).strip()
                if block:
                    sections.append((current_section, None, block))
                buffer.clear()
            current_section = heading
        else:
            buffer.append(line)

    if buffer:
        block = "\n".join(buffer).strip()
        if block:
            sections.append((current_section, None, block))

    if not sections and raw_text.strip():
        sections.append(("Overview", None, raw_text.strip()))
    return title, sections


def _extract_pdf_sections(file_bytes: bytes, default_title: str) -> tuple[str, list[tuple[str, int | None, str]]]:
    """Extract per-page text blocks from PDF bytes."""
    import io

    reader = PdfReader(io.BytesIO(file_bytes))
    sections: list[tuple[str, int | None, str]] = []
    title = default_title
    for page_idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if not extracted:
            continue
        cleaned = re.sub(r"[ \t]+", " ", extracted)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        sections.append((f"Page {page_idx}", page_idx, cleaned))
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = str(reader.metadata.title).strip()
        if meta_title:
            title = meta_title
    return title, sections


def _chunk_section_blocks(
    doc_id: str,
    title: str,
    filename: str,
    sections: list[tuple[str, int | None, str]],
    target_words: int = 200,
    overlap_words: int = 40,
) -> list[DocumentChunk]:
    """Group sentences within each section into overlapping chunks without splitting mid-sentence."""
    chunks: list[DocumentChunk] = []
    chunk_counter = 0

    for section_name, page, block_text in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", block_text) if p.strip()]
        sentences: list[str] = []
        for para in paragraphs:
            normalized_para = re.sub(r"\s+", " ", para)
            sentences.extend(_split_sentences(normalized_para))

        if not sentences:
            continue

        current_sents: list[str] = []
        current_words = 0

        for sent in sentences:
            sent_words = len(sent.split())
            if current_sents and current_words + sent_words > target_words:
                chunk_text = " ".join(current_sents).strip()
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}__c{chunk_counter:03d}",
                        doc_id=doc_id,
                        title=title,
                        source_filename=filename,
                        section=section_name,
                        page=page,
                        chunk_index=chunk_counter,
                        text=chunk_text,
                        word_count=len(chunk_text.split()),
                    )
                )
                chunk_counter += 1

                # Keep trailing sentences up to overlap_words for context continuity.
                overlap_sents: list[str] = []
                overlap_count = 0
                for prev_sent in reversed(current_sents):
                    w = len(prev_sent.split())
                    if overlap_count + w <= overlap_words or not overlap_sents:
                        overlap_sents.insert(0, prev_sent)
                        overlap_count += w
                    else:
                        break
                current_sents = overlap_sents
                current_words = overlap_count

            current_sents.append(sent)
            current_words += sent_words

        if current_sents:
            chunk_text = " ".join(current_sents).strip()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}__c{chunk_counter:03d}",
                    doc_id=doc_id,
                    title=title,
                    source_filename=filename,
                    section=section_name,
                    page=page,
                    chunk_index=chunk_counter,
                    text=chunk_text,
                    word_count=len(chunk_text.split()),
                )
            )
            chunk_counter += 1

    return chunks


def ingest_bytes(
    filename: str,
    content: bytes,
    doc_id: str | None = None,
    target_words: int = 200,
    overlap_words: int = 40,
) -> list[DocumentChunk]:
    """Ingest a PDF, Markdown, or plain text file from bytes into DocumentChunks."""
    suffix = Path(filename).suffix.lower()
    resolved_doc_id = doc_id or slugify_doc_id(filename)
    default_title = Path(filename).stem.replace("_", " ").replace("-", " ").title()

    if suffix == ".pdf":
        title, sections = _extract_pdf_sections(content, default_title)
    elif suffix in {".md", ".markdown"}:
        text = content.decode("utf-8", errors="replace")
        title, sections = _extract_markdown_sections(text, default_title)
    elif suffix in {".txt", ".text"}:
        text = content.decode("utf-8", errors="replace")
        title = default_title
        sections = [("Document", None, text.strip())] if text.strip() else []
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: .pdf, .md, .txt")

    return _chunk_section_blocks(
        doc_id=resolved_doc_id,
        title=title,
        filename=filename,
        sections=sections,
        target_words=target_words,
        overlap_words=overlap_words,
    )


def ingest_directory(
    corpus_dir: Path,
    target_words: int = 200,
    overlap_words: int = 40,
) -> list[DocumentChunk]:
    """Ingest all supported files inside a directory sorted deterministically by filename."""
    if not corpus_dir.exists():
        return []
    supported = {".pdf", ".md", ".markdown", ".txt"}
    all_chunks: list[DocumentChunk] = []
    for path in sorted(corpus_dir.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and path.suffix.lower() in supported:
            all_chunks.extend(
                ingest_bytes(
                    filename=path.name,
                    content=path.read_bytes(),
                    target_words=target_words,
                    overlap_words=overlap_words,
                )
            )
    return all_chunks
