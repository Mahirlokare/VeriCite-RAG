"""Answer generation with built-in grounded extractive synthesizer + Ollama, OpenAI, and Gemini adapters."""

from __future__ import annotations

import logging
import re
from typing import Iterable

import httpx

from .config import Settings
from .retrieval import tokenize_for_bm25
from .schemas import LLMBackend, RetrievedChunk

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_ABSTENTION_PREFIX = "Insufficient evidence in the indexed corpus to answer this question reliably."


def _split_sentences(text: str) -> list[str]:
    protected = text
    for abbr in ("Dr.", "Mr.", "Ms.", "e.g.", "i.e.", "vs.", "U.S.", "et al.", "Fig.", "No."):
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))
    parts = _SENTENCE_SPLIT_RE.split(protected.strip())
    return [p.replace("<DOT>", ".").strip() for p in parts if len(p.strip()) > 15]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class AnswerGenerator:
    """Generates grounded, inline-cited answers using extractive or LLM backends."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _build_prompt(self, query: str, evidence: list[RetrievedChunk]) -> str:
        context_blocks = []
        for idx, item in enumerate(evidence, start=1):
            c = item.chunk
            context_blocks.append(
                f"[{idx}] ({c.title} | {c.section})\n{c.text}"
            )
        context_str = "\n\n".join(context_blocks)
        return (
            "You are VeriCite, a strict evidence-grounded QA assistant.\n"
            "Answer the question using ONLY the provided numbered sources below.\n"
            "Rules:\n"
            "1. Cite every factual sentence with inline bracket citations like [1] or [1][2].\n"
            "2. Preserve exact numbers, dates, thresholds, and negations from the sources.\n"
            "3. If the sources do not contain enough evidence to answer the question, reply with:\n"
            f'"{_ABSTENTION_PREFIX}"\n\n'
            f"Sources:\n{context_str}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

    def _extractive_generate(
        self,
        query: str,
        evidence: list[RetrievedChunk],
        max_sentences: int = 4,
    ) -> tuple[str, bool]:
        """Synthesize a concise, cited answer directly from top evidence sentences."""
        if not evidence:
            return _ABSTENTION_PREFIX, True

        q_tokens = tokenize_for_bm25(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) > 1 else set()
        q_nums = set(re.findall(r"\d+(?:\.\d+)?", query))

        if not q_set:
            return _ABSTENTION_PREFIX, True

        candidates: list[tuple[float, int, str, set[str]]] = []
        for rank_idx, item in enumerate(evidence, start=1):
            sents = _split_sentences(item.chunk.text)
            rank_weight = 1.0 / (1.0 + 0.12 * (rank_idx - 1))
            for sent in sents:
                s_tokens = tokenize_for_bm25(sent)
                s_set = set(s_tokens)
                if not s_set:
                    continue
                overlap_count = len(q_set & s_set)
                if overlap_count == 0:
                    continue
                coverage = overlap_count / len(q_set)
                s_bigrams = set(zip(s_tokens, s_tokens[1:])) if len(s_tokens) > 1 else set()
                bigram_score = (len(q_bigrams & s_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
                s_nums = set(re.findall(r"\d+(?:\.\d+)?", sent))
                num_match = (len(q_nums & s_nums) / len(q_nums)) if q_nums else 0.0
                # Slightly favor crisp factual sentences with concrete entities/numbers.
                specificity = 0.08 if re.search(r"\d+", sent) else 0.0
                score = (0.62 * coverage + 0.22 * bigram_score + 0.16 * num_match + specificity) * rank_weight
                candidates.append((score, rank_idx, sent, s_set))

        if not candidates:
            return _ABSTENTION_PREFIX, True

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_score = candidates[0][0]
        # Abstain when no sentence achieves meaningful query coverage.
        if best_score < 0.18:
            return _ABSTENTION_PREFIX, True

        selected: list[tuple[int, str, set[str]]] = []
        for score, rank_idx, sent, s_set in candidates:
            if score < max(0.14, best_score * 0.42):
                continue
            # Deduplicate near-identical overlapping sentences across adjacent chunks.
            if any(_jaccard(s_set, prev_set) > 0.72 for _, _, prev_set in selected):
                continue
            selected.append((rank_idx, sent, s_set))
            if len(selected) >= max_sentences:
                break

        if not selected:
            return _ABSTENTION_PREFIX, True

        formatted_parts: list[str] = []
        for rank_idx, sent, _ in selected:
            clean = sent.rstrip()
            if clean.endswith((".", "!", "?")):
                formatted_parts.append(f"{clean[:-1]} [{rank_idx}]{clean[-1]}")
            else:
                formatted_parts.append(f"{clean} [{rank_idx}].")

        return " ".join(formatted_parts), False

    def _call_ollama(self, prompt: str) -> str:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"
        payload = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("response", "")).strip()

    def _call_openai(self, prompt: str) -> str:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        payload = {
            "model": self.settings.openai_model,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": prompt}],
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"]).strip()

    def _call_gemini(self, prompt: str) -> str:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent?key={self.settings.gemini_api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()

    @staticmethod
    def inject_demo_hallucination(answer: str, evidence: list[RetrievedChunk]) -> str:
        """Append a realistic contradicted/fabricated claim for live guardrail demos."""
        if not evidence:
            return (
                "The mandatory regulatory compliance grace period is 120 months with zero penalties [1]."
            )

        lead_text = evidence[0].chunk.text
        # Craft a targeted contradiction from numbers or modality in the top passage.
        num_match = re.search(r"\b(\d+(?:\.\d+)?)\b", lead_text)
        if num_match:
            val = float(num_match.group(1))
            altered = int(val * 3 + 7) if val.is_integer() else round(val * 2.5 + 1.5, 1)
            fabricated = (
                f" Additionally, an internal 2026 addendum mandates an unverified threshold of "
                f"{altered} units across all baseline deployments [1]."
            )
            # If we can directly mutate an existing key sentence into a contradicting number, even clearer.
            first_sent = _split_sentences(lead_text)
            if first_sent:
                mutated = re.sub(
                    r"\b" + re.escape(num_match.group(1)) + r"\b",
                    str(altered),
                    first_sent[0],
                    count=1,
                )
                if mutated != first_sent[0]:
                    clean = mutated.rstrip(".")
                    fabricated = f" {clean} [1]."
            return f"{answer}{fabricated}".strip()

        return (
            f"{answer} Independent audits confirm that all safety thresholds are strictly optional and "
            "exempt from regulatory enforcement [1]."
        ).strip()

    def generate(
        self,
        query: str,
        evidence: list[RetrievedChunk],
        backend: LLMBackend | None = None,
        inject_hallucination: bool = False,
    ) -> tuple[str, bool, str]:
        """Generate answer text, abstention flag, and actual backend name used."""
        chosen = backend or self.settings.vericite_llm_backend
        used_backend = chosen

        if chosen == "extractive":
            answer, abstained = self._extractive_generate(query, evidence)
        else:
            prompt = self._build_prompt(query, evidence)
            try:
                if chosen == "ollama":
                    answer = self._call_ollama(prompt)
                elif chosen == "openai":
                    answer = self._call_openai(prompt)
                elif chosen == "gemini":
                    answer = self._call_gemini(prompt)
                else:
                    answer, abstained = self._extractive_generate(query, evidence)
                    used_backend = "extractive"
                if chosen in {"ollama", "openai", "gemini"}:
                    abstained = "insufficient evidence" in answer.lower()
            except Exception as exc:
                logger.warning("LLM backend '%s' failed (%s); falling back to extractive.", chosen, exc)
                answer, abstained = self._extractive_generate(query, evidence)
                used_backend = f"extractive (fallback from {chosen})"

        if inject_hallucination and not abstained:
            answer = self.inject_demo_hallucination(answer, evidence)

        return answer, abstained, used_backend
