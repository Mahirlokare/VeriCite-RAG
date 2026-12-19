"""Tests for atomic claim decomposition and NLI verification."""

from vericite.config import Settings
from vericite.schemas import DocumentChunk, RetrievedChunk
from vericite.verifier import ClaimDecomposer, ClaimVerifier


def _make_evidence() -> list[RetrievedChunk]:
    chunk1 = DocumentChunk(
        chunk_id="sepsis__c000",
        doc_id="clinical_sepsis_guidelines",
        title="Sepsis Guidelines",
        source_filename="clinical_sepsis_guidelines.md",
        section="Resuscitation",
        chunk_index=0,
        text=(
            "Clinicians must not use the qSOFA score as a single screening tool for sepsis. "
            "Guidelines suggest administering at least 30 mL/kg of intravenous crystalloid fluid within 3 hours. "
            "The recommended initial target Mean Arterial Pressure is 65 mmHg using norepinephrine."
        ),
        word_count=45,
    )
    return [RetrievedChunk(chunk=chunk1, rank=1, final_score=0.95)]


def test_claim_decomposition_splits_and_extracts_citations():
    ans = (
        "Administer 30 mL/kg crystalloid within 3 hours [1]. "
        "Norepinephrine is the first-line vasopressor targeting MAP 65 mmHg [1][2]."
    )
    claims = ClaimDecomposer.decompose(ans)
    assert len(claims) == 2
    assert claims[0][1] == [1]
    assert claims[1][1] == [1, 2]
    assert "[1]" not in claims[0][0]


def test_verifier_detects_supported_claim():
    verifier = ClaimVerifier(Settings(vericite_offline=True))
    evidence = _make_evidence()
    claims = verifier.verify_claims(
        "Guidelines suggest administering at least 30 mL/kg of intravenous crystalloid fluid within 3 hours [1].",
        evidence,
    )
    assert len(claims) == 1
    assert claims[0].verdict == "SUPPORTED"
    assert claims[0].entailment_score > 0.55


def test_verifier_catches_numeric_contradiction():
    verifier = ClaimVerifier(Settings(vericite_offline=True))
    evidence = _make_evidence()
    claims = verifier.verify_claims(
        "Guidelines suggest administering 90 mL/kg of intravenous crystalloid fluid within 12 hours [1].",
        evidence,
    )
    assert len(claims) == 1
    assert claims[0].verdict == "CONTRADICTED"
    assert claims[0].contradiction_score >= 0.48


def test_verifier_catches_negation_flip():
    verifier = ClaimVerifier(Settings(vericite_offline=True))
    evidence = _make_evidence()
    claims = verifier.verify_claims(
        "Clinicians should use the qSOFA score as a single screening tool for sepsis [1].",
        evidence,
    )
    assert len(claims) == 1
    assert claims[0].verdict == "CONTRADICTED"


def test_verifier_marks_unrelated_claim_unsupported():
    verifier = ClaimVerifier(Settings(vericite_offline=True))
    evidence = _make_evidence()
    claims = verifier.verify_claims(
        "Quantum error-correcting surface codes require cryogenic dilution refrigerators [1].",
        evidence,
    )
    assert len(claims) == 1
    assert claims[0].verdict == "UNSUPPORTED"
