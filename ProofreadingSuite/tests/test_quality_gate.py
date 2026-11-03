"""
Unit tests for Quality Gate and Semantic Faithfulness Verifier (Phase 3).
"""
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

import pytest
from paper_grounding import DocumentGroundingContext, SentenceContext
from quality_gate import (
    compute_word_diff,
    verify_and_score_candidate,
    verify_citation_integrity,
)


def test_compute_word_diff():
    orig = "The criteria was evaluated across hospitals."
    repl = "The criteria were evaluated across hospitals."

    diff = compute_word_diff(orig, repl)
    assert len(diff) >= 3

    # Ensure replacement block is identified
    repl_block = next((d for d in diff if d["type"] == "replace"), None)
    assert repl_block is not None
    assert repl_block["removed"] == "was"
    assert repl_block["added"] == "were"


def test_verify_citation_integrity_detects_preserved_citations():
    orig = "This matches the findings in [1] and (Smith et al., 2020)."
    good_repl = "This finding aligns with results in [1] and (Smith et al., 2020)."
    bad_repl = "This finding aligns with results."

    intact_good, missing_good = verify_citation_integrity(orig, good_repl)
    assert intact_good is True
    assert len(missing_good) == 0

    intact_bad, missing_bad = verify_citation_integrity(orig, bad_repl)
    assert intact_bad is False
    assert "[1]" in missing_bad
    assert "(Smith et al., 2020)" in missing_bad


def test_verify_and_score_candidate():
    orig = "The criteria was evaluated [1]."
    repl = "The criteria were evaluated [1]."

    sent_ctx = SentenceContext(
        sentence_idx=0,
        section_heading="3. Methodology",
        section_role="Methodology",
        prev_sentence="Preprocessing completed.",
    )
    doc_ctx = DocumentGroundingContext(
        domain_keywords=["federated learning"],
    )

    def mock_classifier(s):
        return {"verdict": "acceptable", "confidence": 0.95}

    result = verify_and_score_candidate(
        orig,
        repl,
        sentence_ctx=sent_ctx,
        doc_ctx=doc_ctx,
        classifier_eval_fn=mock_classifier,
    )

    assert result["is_acceptable"] is True
    assert result["verdict"] == "acceptable"
    assert result["citation_integrity"] is True
    assert "Methodology" in result["grounding_chip"]
    assert "Discourse-Grounded" in result["grounding_chip"]
    assert len(result["word_diff"]) > 0
