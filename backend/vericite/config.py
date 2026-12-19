"""Application configuration via environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for VeriCite retrieval, verification, and generation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    vericite_data_dir: Path = _default_project_root() / "data"
    vericite_storage_dir: Path = _default_project_root() / "data" / "index_store"
    vericite_offline: bool = False

    vericite_embed_backend: Literal["auto", "fastembed", "tfidf"] = "auto"
    vericite_rerank_backend: Literal["auto", "fastembed", "lexical"] = "auto"
    vericite_nli_backend: Literal["auto", "onnx_deberta", "heuristic"] = "auto"
    vericite_llm_backend: Literal["extractive", "ollama", "openai", "gemini"] = "extractive"

    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    nli_model_id: str = "Xenova/nli-deberta-v3-small"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    chunk_target_words: int = 200
    chunk_overlap_words: int = 40
    rrf_k: int = 60

    @property
    def corpus_dir(self) -> Path:
        return self.vericite_data_dir / "corpus"

    @property
    def benchmark_path(self) -> Path:
        return self.vericite_data_dir / "eval_benchmark.json"

    @property
    def eval_results_path(self) -> Path:
        return self.vericite_data_dir / "eval_results.json"


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings()
