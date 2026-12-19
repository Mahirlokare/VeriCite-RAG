"""Pluggable embedding backends: FastEmbed ONNX (bge-small) with TF-IDF + SVD offline fallback."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import Settings

logger = logging.getLogger(__name__)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array safely."""
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class EmbeddingBackend(Protocol):
    """Interface for dense vector embedding backends."""

    name: str

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        """Fit (if stateful) and embed corpus document texts."""
        ...

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed texts using an already initialized/fitted backend."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into a 1D normalized vector."""
        ...


class FastEmbedBackend:
    """Local CPU ONNX embeddings via fastembed (BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.name = f"fastembed:{model_name}"

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        return self.embed_texts(texts)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        return _l2_normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.array(list(self._model.query_embed(query)), dtype=np.float32)
        return _l2_normalize(vec)[0]


class TfidfSvdBackend:
    """Zero-download TF-IDF + SVD semantic projection backend for offline/fast tests."""

    def __init__(self, n_components: int = 128) -> None:
        self._n_components = n_components
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8000,
            stop_words="english",
        )
        self._svd: TruncatedSVD | None = None
        self._fitted = False
        self.name = "tfidf-svd-offline"

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            self._fitted = False
            return np.zeros((0, self._n_components), dtype=np.float32)
        tfidf = self._vectorizer.fit_transform(texts)
        max_rank = min(self._n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if max_rank >= 8:
            self._svd = TruncatedSVD(n_components=max_rank, random_state=42)
            dense = self._svd.fit_transform(tfidf).astype(np.float32)
        else:
            self._svd = None
            dense = tfidf.toarray().astype(np.float32)
        self._fitted = True
        return _l2_normalize(dense)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._n_components), dtype=np.float32)
        if not self._fitted:
            return self.fit_documents(texts)
        tfidf = self._vectorizer.transform(texts)
        dense = (
            self._svd.transform(tfidf).astype(np.float32)
            if self._svd is not None
            else tfidf.toarray().astype(np.float32)
        )
        return _l2_normalize(dense)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            return np.zeros((self._n_components,), dtype=np.float32)
        return self.embed_texts([query])[0]


class EmbeddingProvider:
    """Selects and manages the active embedding backend with automatic fallback."""

    def __init__(self, settings: Settings) -> None:
        self.backend: EmbeddingBackend
        mode = settings.vericite_embed_backend
        if settings.vericite_offline or mode == "tfidf":
            self.backend = TfidfSvdBackend()
            return

        try:
            self.backend = FastEmbedBackend(model_name=settings.fastembed_model)
        except Exception as exc:
            if mode == "fastembed":
                logger.warning("FastEmbed requested but failed (%s); falling back to TF-IDF SVD.", exc)
            else:
                logger.info("Using TF-IDF SVD embedding fallback (%s).", exc)
            self.backend = TfidfSvdBackend()

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        return self.backend.fit_documents(texts)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self.backend.embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self.backend.embed_query(query)
