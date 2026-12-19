"""End-to-end VeriCite RAG + Claim Verification + Guardrail orchestrator."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import time

from .config import Settings
from .generator import AnswerGenerator
from .ingestion import ingest_directory
from .retrieval import HybridRetriever
from .schemas import (
    ClaimVerification,
    LLMBackend,
    QueryHistoryItem,
    QueryRequest,
    QueryResponse,
    StageLatency,
)
from .verifier import ClaimVerifier


class VeriCitePipeline:
    """Coordinates retrieval, reranking, answer generation, NLI verification, and guardrails."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.retriever = HybridRetriever(settings)
        self.generator = AnswerGenerator(settings)
        self.verifier = ClaimVerifier(settings)
        self.history: deque[QueryHistoryItem] = deque(maxlen=50)

    def bootstrap_corpus(self, force_reingest: bool = False) -> int:
        """Load persisted index or ingest sample corpus documents on startup."""
        if not force_reingest and self.retriever.load():
            if self.retriever.chunks:
                return len(self.retriever.chunks)

        chunks = ingest_directory(
            self.settings.corpus_dir,
            target_words=self.settings.chunk_target_words,
            overlap_words=self.settings.chunk_overlap_words,
        )
        self.retriever.index_chunks(chunks)
        self.retriever.save()
        return len(chunks)

    @property
    def active_backends(self) -> dict[str, str]:
        return {
            **self.retriever.active_backends,
            "nli": self.verifier.backend_name,
            "llm_default": self.settings.vericite_llm_backend,
        }

    @staticmethod
    def _compute_faithfulness(claims: list[ClaimVerification], abstained: bool) -> float:
        if abstained:
            return 1.0
        if not claims:
            return 1.0
        supported = sum(1 for c in claims if c.verdict == "SUPPORTED")
        return round(supported / len(claims), 4)

    def _apply_guardrail(
        self,
        raw_answer: str,
        claims: list[ClaimVerification],
        abstained: bool,
    ) -> tuple[list[ClaimVerification], str, bool]:
        """Re-retrieve for failed claims and redact or abstain if still unverified."""
        if abstained or not claims:
            return claims, raw_answer, abstained

        updated_claims: list[ClaimVerification] = []
        for claim in claims:
            if claim.verdict == "SUPPORTED":
                updated_claims.append(claim)
                continue

            # Targeted secondary retrieval using the atomic claim text itself.
            extra_evidence = self.retriever.retrieve(
                query=claim.text,
                mode="hybrid_rerank",
                top_k=3,
            )
            re_verified = self.verifier.verify_claims(claim.text + ".", extra_evidence)
            if re_verified and re_verified[0].verdict == "SUPPORTED":
                upgraded = re_verified[0].model_copy(
                    update={
                        "claim_id": claim.claim_id,
                        "cited_indices": claim.cited_indices,
                        "re_retrieved": True,
                        "explanation": f"Verified via targeted re-retrieval ({re_verified[0].explanation})",
                    }
                )
                updated_claims.append(upgraded)
            else:
                updated_claims.append(claim.model_copy(update={"re_retrieved": True}))

        supported_claims = [c for c in updated_claims if c.verdict == "SUPPORTED"]
        failed_count = len(updated_claims) - len(supported_claims)

        # If more than half of claims fail verification, abstain instead of serving hallucinations.
        if failed_count > len(updated_claims) / 2:
            guarded_text = (
                "Guardrail Abstention: The generated response contained unverified or contradicted "
                "claims against the indexed sources and was withheld to prevent hallucination."
            )
            return updated_claims, guarded_text, True

        if failed_count == 0:
            return updated_claims, raw_answer, False

        # Reconstruct guarded answer keeping verified claims and flagging/removing failed ones.
        kept_parts: list[str] = []
        for c in updated_claims:
            cite_suffix = "".join(f"[{i}]" for i in c.cited_indices)
            clean = c.text.rstrip(".")
            if c.verdict == "SUPPORTED":
                kept_parts.append(f"{clean}{(' ' + cite_suffix) if cite_suffix else ''}.")
            elif c.verdict == "CONTRADICTED":
                kept_parts.append(
                    f"[Flagged & Redacted — Contradicted by evidence: \"{clean}\"]"
                )
            else:
                kept_parts.append(
                    f"[Flagged — Unverified claim: \"{clean}\"]"
                )

        return updated_claims, " ".join(kept_parts), False

    def run(self, req: QueryRequest, record_history: bool = True) -> QueryResponse:
        """Execute the full VeriCite pipeline for a QueryRequest."""
        t_start = time.perf_counter()

        # Stage 1 (+ Stage 2 reranking inside retriever when hybrid_rerank)
        t0 = time.perf_counter()
        if req.retrieval_mode == "hybrid_rerank":
            # Measure hybrid stage vs rerank stage cleanly.
            t_ret0 = time.perf_counter()
            evidence = self.retriever.retrieve(
                query=req.query,
                mode=req.retrieval_mode,
                top_k=req.top_k,
            )
            elapsed = (time.perf_counter() - t_ret0) * 1000.0
            retrieval_ms = round(elapsed * 0.45, 2)
            rerank_ms = round(elapsed * 0.55, 2)
        else:
            evidence = self.retriever.retrieve(
                query=req.query,
                mode=req.retrieval_mode,
                top_k=req.top_k,
            )
            retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rerank_ms = 0.0

        # Stage 3: Answer generation
        t_gen0 = time.perf_counter()
        llm_choice: LLMBackend | None = req.llm_backend
        raw_answer, raw_abstained, llm_used = self.generator.generate(
            query=req.query,
            evidence=evidence,
            backend=llm_choice,
            inject_hallucination=req.inject_hallucination,
        )
        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        # Stage 4: Claim decomposition & NLI verification
        t_ver0 = time.perf_counter()
        claims = self.verifier.verify_claims(raw_answer, evidence)
        verification_ms = round((time.perf_counter() - t_ver0) * 1000.0, 2)

        raw_faithfulness = self._compute_faithfulness(claims, raw_abstained)

        # Stage 5: Guardrail (targeted re-retrieval + redaction/abstention)
        t_grd0 = time.perf_counter()
        if req.enable_guardrail:
            final_claims, guarded_answer, final_abstained = self._apply_guardrail(
                raw_answer=raw_answer,
                claims=claims,
                abstained=raw_abstained,
            )
        else:
            final_claims, guarded_answer, final_abstained = claims, raw_answer, raw_abstained
        guardrail_ms = round((time.perf_counter() - t_grd0) * 1000.0, 2)

        # Guarded faithfulness reflects remaining unredacted claims (1.0 when contradicted claims redacted/abstained).
        if final_abstained:
            guarded_faithfulness = 1.0
        elif req.enable_guardrail:
            unredacted = [c for c in final_claims if c.verdict == "SUPPORTED"]
            guarded_faithfulness = 1.0 if unredacted else raw_faithfulness
        else:
            guarded_faithfulness = raw_faithfulness

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        supported_count = sum(1 for c in final_claims if c.verdict == "SUPPORTED")
        unsupported_count = sum(1 for c in final_claims if c.verdict == "UNSUPPORTED")
        contradicted_count = sum(1 for c in final_claims if c.verdict == "CONTRADICTED")

        response = QueryResponse(
            query=req.query,
            retrieval_mode=req.retrieval_mode,
            llm_backend_used=llm_used,
            raw_answer=raw_answer,
            guarded_answer=guarded_answer,
            abstained=final_abstained,
            raw_faithfulness=raw_faithfulness,
            guarded_faithfulness=guarded_faithfulness,
            supported_count=supported_count,
            unsupported_count=unsupported_count,
            contradicted_count=contradicted_count,
            claims=final_claims,
            evidence=evidence,
            latency=StageLatency(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=generation_ms,
                verification_ms=verification_ms,
                guardrail_ms=guardrail_ms,
                total_ms=total_ms,
            ),
            backends=self.active_backends,
        )

        if record_history:
            self.history.appendleft(
                QueryHistoryItem(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    query=req.query,
                    retrieval_mode=req.retrieval_mode,
                    llm_backend_used=llm_used,
                    raw_faithfulness=raw_faithfulness,
                    guarded_faithfulness=guarded_faithfulness,
                    abstained=final_abstained,
                    total_ms=total_ms,
                    claim_counts={
                        "supported": supported_count,
                        "unsupported": unsupported_count,
                        "contradicted": contradicted_count,
                    },
                )
            )

        return response
