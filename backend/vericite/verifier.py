"""Atomic claim decomposition and Natural Language Inference (NLI) verification engine."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import Settings
from .retrieval import tokenize_for_bm25
from .schemas import ClaimVerdict, ClaimVerification, RetrievedChunk

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")

_NEGATION_WORDS = frozenset(
    {
        "not", "no", "never", "neither", "nor", "none", "cannot", "can't",
        "must not", "prohibited", "forbidden", "banned", "contraindicated",
        "exempt", "optional", "omitted", "without", "excluded",
    }
)

_ANTONYM_PAIRS: list[tuple[str, str]] = [
    ("prohibited", "permitted"),
    ("prohibited", "allowed"),
    ("prohibited", "encouraged"),
    ("forbidden", "permitted"),
    ("banned", "allowed"),
    ("mandatory", "optional"),
    ("required", "optional"),
    ("addressable", "mandatory"),
    ("recommended", "contraindicated"),
    ("increases", "decreases"),
    ("increase", "decrease"),
    ("higher", "lower"),
    ("above", "below"),
    ("exceeding", "below"),
    ("always", "never"),
    ("sole", "multiple"),
]


class ClaimDecomposer:
    """Splits generated answers into atomic factual propositions with citation indices."""

    @staticmethod
    def decompose(answer: str) -> list[tuple[str, list[int]]]:
        """Return list of (claim_text, cited_1_based_indices)."""
        text = answer.strip()
        if not text:
            return []
        if text.lower().startswith("insufficient evidence in the indexed corpus"):
            return []

        protected = text
        for abbr in ("Dr.", "Mr.", "Ms.", "e.g.", "i.e.", "vs.", "U.S.", "et al.", "Fig.", "No."):
            protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))

        raw_sentences = _SENTENCE_SPLIT_RE.split(protected)
        claims: list[tuple[str, list[int]]] = []

        for sent in raw_sentences:
            restored = sent.replace("<DOT>", ".").strip()
            if not restored or len(restored) < 12:
                continue

            # Extract citations from sentence before optional semicolon splitting.
            sent_citations = [int(m) for m in _CITATION_RE.findall(restored)]
            # Split compound statements joined by semicolons when each side is a substantive clause.
            sub_clauses = [part.strip() for part in re.split(r";\s+", restored) if len(part.strip()) >= 18]
            if len(sub_clauses) <= 1:
                sub_clauses = [restored]

            for clause in sub_clauses:
                clause_citations = [int(m) for m in _CITATION_RE.findall(clause)] or sent_citations
                clean_claim = _CITATION_RE.sub("", clause).strip()
                clean_claim = re.sub(r"\s+([.,!?])", r"\1", clean_claim)
                clean_claim = re.sub(r"\s{2,}", " ", clean_claim).strip()
                if len(clean_claim.split()) >= 4:
                    claims.append((clean_claim, sorted(set(clause_citations))))

        return claims


class NLIBackend(Protocol):
    """Interface for scoring (premise, hypothesis) pairs into NLI probabilities."""

    name: str

    def predict(self, premise: str, hypothesis: str) -> tuple[float, float, float, str]:
        """Return (entailment, neutral, contradiction, reason)."""
        ...


class OnnxDebertaNLI:
    """CPU ONNX DeBERTa-v3-small NLI scorer using dynamic id2label mapping."""

    def __init__(self, model_id: str = "Xenova/nli-deberta-v3-small") -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        config_path = hf_hub_download(repo_id=model_id, filename="config.json")
        tokenizer_path = hf_hub_download(repo_id=model_id, filename="tokenizer.json")
        model_path = self._download_onnx(hf_hub_download, model_id)

        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        id2label = {int(k): str(v).lower() for k, v in cfg.get("id2label", {}).items()}
        self._label_idx = self._resolve_label_indices(id2label)

        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(max_length=512)
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        self.name = f"onnx:{model_id}"

    @staticmethod
    def _download_onnx(hf_hub_download, model_id: str) -> str:
        for candidate in ("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"):
            try:
                return hf_hub_download(repo_id=model_id, filename=candidate)
            except Exception:
                continue
        raise RuntimeError(f"No ONNX model artifact found in {model_id}")

    @staticmethod
    def _resolve_label_indices(id2label: dict[int, str]) -> dict[str, int]:
        mapping: dict[str, int] = {}
        for idx, label in id2label.items():
            if "entail" in label:
                mapping["entailment"] = idx
            elif "contradict" in label:
                mapping["contradiction"] = idx
            elif "neutral" in label:
                mapping["neutral"] = idx
        if len(mapping) != 3:
            # Default DeBERTa MNLI order: 0=contradiction, 1=entailment, 2=neutral
            return {"contradiction": 0, "entailment": 1, "neutral": 2}
        return mapping

    def predict(self, premise: str, hypothesis: str) -> tuple[float, float, float, str]:
        enc = self._tokenizer.encode(premise, hypothesis)
        inputs: dict[str, np.ndarray] = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        if "token_type_ids" in self._input_names:
            inputs["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)

        logits = self._session.run(None, inputs)[0][0].astype(np.float64)
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)

        ent = float(probs[self._label_idx["entailment"]])
        neu = float(probs[self._label_idx["neutral"]])
        con = float(probs[self._label_idx["contradiction"]])
        return ent, neu, con, "ONNX DeBERTa-v3 NLI inference"


def _normalize_number(num_str: str) -> str:
    return num_str.replace(",", "").rstrip("%").lower()


def _extract_numbers(text: str) -> list[str]:
    return [_normalize_number(n) for n in _NUMBER_RE.findall(text)]


def _has_negation_cue(text: str) -> bool:
    lowered = f" {text.lower()} "
    if any(f" {neg} " in lowered for neg in _NEGATION_WORDS):
        return True
    return bool(re.search(r"\b(?:n't|not|no|never|must not|cannot|prohibited|contraindicated)\b", lowered))


def _check_numeric_and_polarity_conflict(claim: str, sentence: str) -> tuple[bool, str]:
    """Detect explicit numeric mismatches or negation/antonym flips on an aligned sentence."""
    c_nums = set(_extract_numbers(claim))
    s_nums = set(_extract_numbers(sentence))

    c_tokens = set(tokenize_for_bm25(claim))
    s_tokens = set(tokenize_for_bm25(sentence))
    shared_content = len(c_tokens & s_tokens)

    # Numeric contradiction: claim introduces numbers absent in a closely matching evidence sentence.
    if c_nums and s_nums and shared_content >= 3:
        unmatched_claim_nums = c_nums - s_nums
        unmatched_sent_nums = s_nums - c_nums
        if unmatched_claim_nums and unmatched_sent_nums:
            return (
                True,
                f"Numeric mismatch: claim states {sorted(unmatched_claim_nums)} vs evidence {sorted(unmatched_sent_nums)}",
            )

    # Polarity / negation flip on same topic.
    if shared_content >= 3:
        c_neg = _has_negation_cue(claim)
        s_neg = _has_negation_cue(sentence)
        if c_neg != s_neg:
            return True, "Negation polarity reversal detected against evidence sentence"

        c_lower = set(re.findall(r"[a-z]+", claim.lower()))
        s_lower = set(re.findall(r"[a-z]+", sentence.lower()))
        for a, b in _ANTONYM_PAIRS:
            if (a in c_lower and b in s_lower) or (b in c_lower and a in s_lower):
                return True, f"Antonym polarity conflict ('{a}' vs '{b}')"

    return False, ""


class HeuristicNLIVerifier:
    """Deterministic analytical NLI scorer combining token coverage, numeric checks, and negation logic."""

    name = "nli-numeric-polarity"

    @staticmethod
    def _split_premise_sentences(premise: str) -> list[str]:
        parts = _SENTENCE_SPLIT_RE.split(premise.strip())
        return [p.strip() for p in parts if p.strip()] or [premise.strip()]

    def predict(self, premise: str, hypothesis: str) -> tuple[float, float, float, str]:
        h_tokens = tokenize_for_bm25(hypothesis)
        h_set = set(h_tokens)
        if not h_set or not premise.strip():
            return 0.05, 0.90, 0.05, "Empty claim or premise"

        h_bigrams = set(zip(h_tokens, h_tokens[1:])) if len(h_tokens) > 1 else set()
        h_nums = set(_extract_numbers(hypothesis))

        best_ent = 0.0
        best_con = 0.0
        best_reason = "Insufficient lexical/semantic overlap in evidence"

        for sent in self._split_premise_sentences(premise):
            s_tokens = tokenize_for_bm25(sent)
            s_set = set(s_tokens)
            if not s_set:
                continue

            token_cov = len(h_set & s_set) / len(h_set)
            s_bigrams = set(zip(s_tokens, s_tokens[1:])) if len(s_tokens) > 1 else set()
            bigram_cov = (len(h_bigrams & s_bigrams) / len(h_bigrams)) if h_bigrams else token_cov
            s_nums = set(_extract_numbers(sent))
            num_cov = (len(h_nums & s_nums) / len(h_nums)) if h_nums else 1.0

            conflict, conflict_reason = _check_numeric_and_polarity_conflict(hypothesis, sent)
            if conflict and token_cov >= 0.30:
                con_score = min(0.96, 0.62 + 0.34 * token_cov)
                if con_score > best_con:
                    best_con = con_score
                    best_reason = conflict_reason
                continue

            # Weighted entailment score
            support = 0.58 * token_cov + 0.24 * bigram_cov + 0.18 * num_cov
            if h_nums and not (h_nums <= s_nums):
                # Claim asserts numbers not verified in this sentence.
                support *= 0.55

            if support > best_ent:
                best_ent = support
                if support >= 0.62:
                    best_reason = f"High claim-evidence alignment ({token_cov:.0%} token coverage, numbers verified)"
                else:
                    best_reason = f"Partial overlap ({token_cov:.0%} tokens); insufficient to entail full claim"

        if best_con >= 0.55 and best_con >= best_ent:
            con = round(best_con, 4)
            ent = round(min(0.18, (1.0 - con) * 0.45), 4)
            neu = round(max(0.0, 1.0 - con - ent), 4)
            return ent, neu, con, best_reason

        if best_ent >= 0.60:
            ent = round(min(0.97, 0.50 + 0.48 * best_ent), 4)
            con = round(min(0.08, (1.0 - ent) * 0.25), 4)
            neu = round(max(0.0, 1.0 - ent - con), 4)
            return ent, neu, con, best_reason

        neu = round(max(0.55, 0.90 - 0.35 * best_ent), 4)
        ent = round(min(0.42, best_ent * 0.65), 4)
        con = round(max(0.0, 1.0 - neu - ent), 4)
        return ent, neu, con, best_reason


class ClaimVerifier:
    """Verifies atomic claims against cited and retrieved passages using NLI + precision checks."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._heuristic = HeuristicNLIVerifier()
        self.backend: NLIBackend = self._init_backend(settings)

    def _init_backend(self, settings: Settings) -> NLIBackend:
        mode = settings.vericite_nli_backend
        if settings.vericite_offline or mode == "heuristic":
            return self._heuristic
        try:
            return OnnxDebertaNLI(model_id=settings.nli_model_id)
        except Exception as exc:
            logger.info("Using analytical numeric/polarity NLI fallback (%s).", exc)
            return self._heuristic

    @property
    def backend_name(self) -> str:
        return self.backend.name

    @staticmethod
    def _extract_best_snippet(claim: str, passage: str) -> str:
        sentences = _SENTENCE_SPLIT_RE.split(passage.strip())
        if not sentences:
            return passage[:220]
        c_tokens = set(tokenize_for_bm25(claim))
        best_sent = sentences[0]
        best_overlap = -1.0
        for s in sentences:
            s_tokens = set(tokenize_for_bm25(s))
            score = len(c_tokens & s_tokens) / max(1, len(c_tokens))
            if score > best_overlap:
                best_overlap = score
                best_sent = s
        return best_sent.strip()

    def _score_pair(self, premise: str, claim: str) -> tuple[float, float, float, str]:
        ent, neu, con, reason = self.backend.predict(premise, claim)
        # Hybrid safeguard: even when ONNX DeBERTa runs, apply deterministic numeric/negation conflict
        # verification on the tightest matching sentence so subtle number/polarity swaps are never missed.
        if self.backend is not self._heuristic:
            snippet = self._extract_best_snippet(claim, premise)
            conflict, conflict_reason = _check_numeric_and_polarity_conflict(claim, snippet)
            if conflict and con < 0.60:
                h_ent, h_neu, h_con, _ = self._heuristic.predict(snippet, claim)
                if h_con > con:
                    return h_ent, h_neu, h_con, f"{reason}; {conflict_reason}"
        return ent, neu, con, reason

    @staticmethod
    def _decide_verdict(ent: float, neu: float, con: float) -> ClaimVerdict:
        if con >= 0.48 and con >= ent:
            return "CONTRADICTED"
        if ent >= 0.55 and ent > con:
            return "SUPPORTED"
        return "UNSUPPORTED"

    def verify_claims(
        self,
        answer: str,
        evidence: list[RetrievedChunk],
    ) -> list[ClaimVerification]:
        """Decompose answer into atomic claims and verify each against evidence chunks."""
        decomposed = ClaimDecomposer.decompose(answer)
        if not decomposed:
            return []

        results: list[ClaimVerification] = []
        for idx, (claim_text, cited_indices) in enumerate(decomposed, start=1):
            # Prioritize explicitly cited chunks, then fall back to scanning all retrieved chunks.
            candidate_chunks: list[RetrievedChunk] = []
            seen_ids: set[str] = set()
            for c_idx in cited_indices:
                if 1 <= c_idx <= len(evidence):
                    rc = evidence[c_idx - 1]
                    if rc.chunk.chunk_id not in seen_ids:
                        candidate_chunks.append(rc)
                        seen_ids.add(rc.chunk.chunk_id)
            for rc in evidence:
                if rc.chunk.chunk_id not in seen_ids:
                    candidate_chunks.append(rc)
                    seen_ids.add(rc.chunk.chunk_id)

            if not candidate_chunks:
                results.append(
                    ClaimVerification(
                        claim_id=f"c{idx}",
                        text=claim_text,
                        cited_indices=cited_indices,
                        verdict="UNSUPPORTED",
                        entailment_score=0.05,
                        neutral_score=0.90,
                        contradiction_score=0.05,
                        best_evidence_chunk_id=None,
                        best_evidence_snippet="",
                        explanation="No retrieved evidence passages available.",
                    )
                )
                continue

            best_tuple: tuple[float, float, float, str, RetrievedChunk, ClaimVerdict] | None = None
            for rc in candidate_chunks:
                ent, neu, con, reason = self._score_pair(rc.chunk.text, claim_text)
                verdict = self._decide_verdict(ent, neu, con)
                # Rank contradictions & strong entailments above neutral matches; favor cited chunks on ties.
                is_cited = rc.chunk.chunk_id in {
                    evidence[ci - 1].chunk.chunk_id
                    for ci in cited_indices
                    if 1 <= ci <= len(evidence)
                }
                priority = (
                    (2.0 + con) if verdict == "CONTRADICTED" and is_cited
                    else (1.5 + ent) if verdict == "SUPPORTED"
                    else (1.2 + con) if verdict == "CONTRADICTED"
                    else ent
                )
                if best_tuple is None or priority > best_tuple[0]:
                    best_tuple = (priority, ent, neu, con, reason, rc, verdict)

            assert best_tuple is not None
            _, ent, neu, con, reason, best_rc, verdict = best_tuple
            total = ent + neu + con
            if total > 0:
                ent, neu, con = round(ent / total, 4), round(neu / total, 4), round(con / total, 4)

            results.append(
                ClaimVerification(
                    claim_id=f"c{idx}",
                    text=claim_text,
                    cited_indices=cited_indices,
                    verdict=verdict,
                    entailment_score=ent,
                    neutral_score=neu,
                    contradiction_score=con,
                    best_evidence_chunk_id=best_rc.chunk.chunk_id,
                    best_evidence_snippet=self._extract_best_snippet(claim_text, best_rc.chunk.text),
                    explanation=reason,
                )
            )

        return results
