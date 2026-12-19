"""Tests for document ingestion and structure-aware chunking."""

from pathlib import Path

import pytest

from vericite.ingestion import ingest_bytes, ingest_directory, slugify_doc_id


def test_slugify_doc_id():
    assert slugify_doc_id("EU-AI Act 2024.md") == "eu_ai_act_2024"
    assert slugify_doc_id("sepsis_guide.pdf") == "sepsis_guide"


def test_markdown_ingestion_preserves_title_and_sections():
    md = (
        "# Main Policy Title\n\n"
        "## Section Alpha\n"
        "First sentence about compliance rules. Second sentence states 30 days limit.\n\n"
        "## Section Beta\n"
        "Third sentence about encryption AES-256. Fourth sentence explains audit logs.\n"
    ).encode("utf-8")

    chunks = ingest_bytes("policy_doc.md", md, target_words=200, overlap_words=40)
    assert len(chunks) == 2
    assert chunks[0].title == "Main Policy Title"
    assert chunks[0].section == "Section Alpha"
    assert chunks[1].section == "Section Beta"
    assert chunks[0].chunk_id == "policy_doc__c000"


def test_chunk_overlap_and_no_mid_sentence_breaks():
    sentences = [f"Sentence number {i} contains unique token t{i} and factual data." for i in range(1, 25)]
    txt = (" ".join(sentences)).encode("utf-8")

    chunks = ingest_bytes("long_notes.txt", txt, target_words=60, overlap_words=18)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.text.endswith(".")
        assert chunk.word_count > 0

    # Consecutive chunks should share overlapping boundary sentence(s).
    assert any(
        sent in chunks[1].text
        for sent in chunks[0].text.split(". ")
        if len(sent) > 10
    )


def test_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest_bytes("archive.zip", b"dummy")


def test_ingest_sample_corpus_directory():
    corpus_dir = Path(__file__).resolve().parents[2] / "data" / "corpus"
    chunks = ingest_directory(corpus_dir)
    doc_ids = {c.doc_id for c in chunks}
    assert len(doc_ids) == 6
    assert len(chunks) >= 12
