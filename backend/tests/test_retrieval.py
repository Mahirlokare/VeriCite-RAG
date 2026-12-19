"""Tests for BM25, Dense, Hybrid RRF, and Hybrid+Rerank retrieval."""

from vericite.config import Settings
from vericite.ingestion import ingest_bytes
from vericite.retrieval import HybridRetriever


def _build_retriever() -> HybridRetriever:
    settings = Settings(vericite_offline=True)
    retriever = HybridRetriever(settings)

    doc_a = (
        "# EU AI Act\n\n"
        "## Fines\n"
        "Article 5 prohibited AI practices incur fines up to 35 million EUR or 7% of global turnover.\n"
    ).encode("utf-8")
    doc_b = (
        "# Clinical Sepsis\n\n"
        "## Fluids\n"
        "Administer 30 mL/kg intravenous crystalloid fluid within 3 hours and target MAP 65 mmHg with norepinephrine.\n"
    ).encode("utf-8")
    doc_c = (
        "# HIPAA Compliance\n\n"
        "## Breach Notice\n"
        "Under 45 CFR 164.400, notify individuals within 60 calendar days of discovering an unsecured PHI breach.\n"
    ).encode("utf-8")

    chunks = (
        ingest_bytes("eu_ai.md", doc_a)
        + ingest_bytes("sepsis.md", doc_b)
        + ingest_bytes("hipaa.md", doc_c)
    )
    retriever.index_chunks(chunks)
    return retriever


def test_all_four_retrieval_modes_find_expected_doc():
    retriever = _build_retriever()
    query = "What is the Article 5 fine in the EU AI Act?"

    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        results = retriever.retrieve(query, mode=mode, top_k=2)
        assert len(results) == 2
        assert results[0].chunk.doc_id == "eu_ai"
        assert results[0].rank == 1


def test_add_and_delete_document_updates_index():
    retriever = _build_retriever()
    assert len(retriever.list_documents()) == 3

    extra = ingest_bytes(
        "battery_safety.md",
        b"# BESS Safety\n\nNFPA 855 requires 3 feet separation and 25% LEL off-gas venting.\n",
    )
    retriever.add_chunks(extra)
    assert len(retriever.list_documents()) == 4

    res = retriever.retrieve("NFPA 855 separation distance", mode="hybrid_rerank", top_k=1)
    assert res[0].chunk.doc_id == "battery_safety"

    removed = retriever.delete_document("battery_safety")
    assert removed >= 1
    assert len(retriever.list_documents()) == 3
