"""Hybrid retrieval engine: BM25Okapi + Dense Vector Cosine + RRF + Cross-Encoder Reranking."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .embeddings import EmbeddingProvider
from .schemas import DocumentChunk, DocumentInfo, RetrievalMode, RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "what", "when", "where", "which", "who", "why", "how", "will", "with", "under",
        "does", "do", "did", "can", "could", "should", "would",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving alphanumeric codes (e.g., 164.312, 30, qsofa) and filtering stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered or tokens


class RerankerBackend(Protocol):
    """Interface for Stage-2 cross-encoder or lexical rerankers."""

    name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return relevance scores aligned with passages."""
        ...


class FastEmbedCrossEncoder:
    """Local CPU ONNX cross-encoder reranker via fastembed."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)
        self.name = f"cross-encoder:{model_name}"

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.rerank(query, passages)]


class LexicalSemanticReranker:
    """Fast deterministic cross-scorer combining exact term coverage, bigrams, and numeric match."""

    name = "cross-scorer-lexical"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q_tokens = tokenize_for_bm25(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) > 1 else set()
        q_nums = set(re.findall(r"\d+(?:\.\d+)?", query))

        scores: list[float] = []
        for passage in passages:
            p_tokens = tokenize_for_bm25(passage)
            p_set = set(p_tokens)
            if not q_set:
                scores.append(0.0)
                continue
            overlap = len(q_set & p_set) / len(q_set)
            p_bigrams = set(zip(p_tokens, p_tokens[1:])) if len(p_tokens) > 1 else set()
            bigram_overlap = (len(q_bigrams & p_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            p_nums = set(re.findall(r"\d+(?:\.\d+)?", passage))
            num_bonus = (len(q_nums & p_nums) / len(q_nums)) * 0.25 if q_nums else 0.0
            # Reward compact passages where query terms co-occur closely.
            density_bonus = min(0.2, len(q_set & p_set) / max(15.0, len(p_tokens) * 0.25))
            scores.append(round(0.65 * overlap + 0.25 * bigram_overlap + num_bonus + density_bonus, 6))
        return scores


class HybridRetriever:
    """Manages document chunks, BM25 index, dense vectors, RRF fusion, and Stage-2 reranking."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = EmbeddingProvider(settings)
        self.reranker = self._init_reranker(settings)
        self.chunks: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None
        self._dense_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    @staticmethod
    def _init_reranker(settings: Settings) -> RerankerBackend:
        mode = settings.vericite_rerank_backend
        if settings.vericite_offline or mode == "lexical":
            return LexicalSemanticReranker()
        try:
            return FastEmbedCrossEncoder(model_name=settings.fastembed_rerank_model)
        except Exception as exc:
            logger.info("Using lexical cross-scorer reranker fallback (%s).", exc)
            return LexicalSemanticReranker()

    @property
    def active_backends(self) -> dict[str, str]:
        return {
            "embeddings": self.embedder.backend_name,
            "reranker": self.reranker.name,
        }

    def index_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Rebuild BM25 and dense indices from a list of DocumentChunks."""
        self.chunks = list(chunks)
        if not self.chunks:
            self._bm25 = None
            self._dense_matrix = np.zeros((0, 0), dtype=np.float32)
            return

        tokenized_corpus = [
            tokenize_for_bm25(f"{c.title} {c.section} {c.text}") for c in self.chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)
        texts = [f"{c.title} - {c.section}: {c.text}" for c in self.chunks]
        self._dense_matrix = self.embedder.fit_documents(texts)

    def add_chunks(self, new_chunks: list[DocumentChunk]) -> None:
        """Add or replace chunks for a document and refresh indices."""
        if not new_chunks:
            return
        incoming_doc_ids = {c.doc_id for c in new_chunks}
        remaining = [c for c in self.chunks if c.doc_id not in incoming_doc_ids]
        self.index_chunks(remaining + new_chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id and return count removed."""
        before = len(self.chunks)
        remaining = [c for c in self.chunks if c.doc_id != doc_id]
        removed = before - len(remaining)
        if removed > 0:
            self.index_chunks(remaining)
        return removed

    def list_documents(self) -> list[DocumentInfo]:
        """Group chunks by doc_id and return document-level summaries."""
        grouped: dict[str, list[DocumentChunk]] = {}
        for chunk in self.chunks:
            grouped.setdefault(chunk.doc_id, []).append(chunk)

        docs: list[DocumentInfo] = []
        for doc_id, doc_chunks in sorted(grouped.items()):
            doc_chunks.sort(key=lambda c: c.chunk_index)
            first = doc_chunks[0]
            preview_text = first.text[:180].rstrip()
            if len(first.text) > 180:
                preview_text += "..."
            docs.append(
                DocumentInfo(
                    doc_id=doc_id,
                    title=first.title,
                    source_filename=first.source_filename,
                    chunk_count=len(doc_chunks),
                    total_words=sum(c.word_count for c in doc_chunks),
                    preview=preview_text,
                )
            )
        return docs

    def get_document_chunks(self, doc_id: str) -> list[DocumentChunk]:
        """Return ordered chunks belonging to a given doc_id."""
        return sorted(
            [c for c in self.chunks if c.doc_id == doc_id],
            key=lambda c: c.chunk_index,
        )

    def save(self, storage_dir: Path | None = None) -> None:
        """Persist chunks metadata and dense embeddings to disk."""
        target = storage_dir or self.settings.vericite_storage_dir
        target.mkdir(parents=True, exist_ok=True)
        chunks_path = target / "chunks.json"
        vectors_path = target / "embeddings.npy"
        chunks_path.write_text(
            json.dumps([c.model_dump() for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        np.save(vectors_path, self._dense_matrix)

    def load(self, storage_dir: Path | None = None) -> bool:
        """Load persisted chunks from disk and restore indices if present."""
        target = storage_dir or self.settings.vericite_storage_dir
        chunks_path = target / "chunks.json"
        if not chunks_path.exists():
            return False
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        loaded_chunks = [DocumentChunk(**item) for item in raw]
        self.index_chunks(loaded_chunks)
        return True

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks according to the requested retrieval mode."""
        if not self.chunks or self._bm25 is None:
            return []

        n_chunks = len(self.chunks)
        k_limit = min(top_k, n_chunks)

        # Compute BM25 scores for all chunks.
        q_tokens = tokenize_for_bm25(query)
        raw_bm25 = np.array(self._bm25.get_scores(q_tokens), dtype=np.float32)

        # Compute Dense cosine similarity scores for all chunks.
        if self._dense_matrix.size > 0:
            q_vec = self.embedder.embed_query(query)
            if q_vec.shape[0] == self._dense_matrix.shape[1]:
                raw_dense = (self._dense_matrix @ q_vec).astype(np.float32)
            else:
                raw_dense = np.zeros(n_chunks, dtype=np.float32)
        else:
            raw_dense = np.zeros(n_chunks, dtype=np.float32)

        bm25_order = np.argsort(-raw_bm25, kind="stable")
        dense_order = np.argsort(-raw_dense, kind="stable")

        if mode == "bm25":
            selected_indices = bm25_order[:k_limit].tolist()
            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rank=rank,
                    bm25_score=round(float(raw_bm25[idx]), 4),
                    dense_score=round(float(raw_dense[idx]), 4),
                    final_score=round(float(raw_bm25[idx]), 4),
                )
                for rank, idx in enumerate(selected_indices, start=1)
            ]

        if mode == "dense":
            selected_indices = dense_order[:k_limit].tolist()
            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rank=rank,
                    bm25_score=round(float(raw_bm25[idx]), 4),
                    dense_score=round(float(raw_dense[idx]), 4),
                    final_score=round(float(raw_dense[idx]), 4),
                )
                for rank, idx in enumerate(selected_indices, start=1)
            ]

        # Hybrid RRF (and Stage 1 candidate pool for hybrid_rerank)
        pool_size = min(n_chunks, max(15, top_k * 3))
        rrf_k = self.settings.rrf_k
        rrf_scores = np.zeros(n_chunks, dtype=np.float64)

        for rank_pos, idx in enumerate(bm25_order[:pool_size], start=1):
            if raw_bm25[idx] > 0:
                rrf_scores[idx] += 1.0 / (rrf_k + rank_pos)
        for rank_pos, idx in enumerate(dense_order[:pool_size], start=1):
            rrf_scores[idx] += 1.0 / (rrf_k + rank_pos)

        hybrid_order = np.argsort(-rrf_scores, kind="stable")

        if mode == "hybrid":
            selected_indices = hybrid_order[:k_limit].tolist()
            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rank=rank,
                    bm25_score=round(float(raw_bm25[idx]), 4),
                    dense_score=round(float(raw_dense[idx]), 4),
                    rrf_score=round(float(rrf_scores[idx]), 6),
                    final_score=round(float(rrf_scores[idx]), 6),
                )
                for rank, idx in enumerate(selected_indices, start=1)
            ]

        # mode == "hybrid_rerank"
        rerank_pool = hybrid_order[: min(n_chunks, max(15, top_k * 3))].tolist()
        passages = [f"{self.chunks[i].section}: {self.chunks[i].text}" for i in rerank_pool]
        rerank_scores = self.reranker.score(query, passages)

        # Combine cross-encoder score with a tiny RRF tie-breaker for stability.
        scored_candidates = sorted(
            zip(rerank_pool, rerank_scores),
            key=lambda item: (item[1], rrf_scores[item[0]]),
            reverse=True,
        )[:k_limit]

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                rank=rank,
                bm25_score=round(float(raw_bm25[idx]), 4),
                dense_score=round(float(raw_dense[idx]), 4),
                rrf_score=round(float(rrf_scores[idx]), 6),
                rerank_score=round(float(r_score), 4),
                final_score=round(float(r_score), 4),
            )
            for rank, (idx, r_score) in enumerate(scored_candidates, start=1)
        ]
