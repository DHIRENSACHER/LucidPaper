"""
Unit tests for Context-Grounded Sentence Generator (Phase 2).
"""
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

import pytest
from paper_grounding import DocumentGroundingContext, SentenceContext
from sentence_generator import (
    RuleGuidedSynthesizer,
    build_context_prompt,
    generate_contextual_correction,
)


def test_build_context_prompt():
    doc_ctx = DocumentGroundingContext(
        title="Federated Optimization in Healthcare",
        domain_keywords=["federated learning", "healthcare", "convergence"],
    )
    sent_ctx = SentenceContext(
        sentence_idx=2,
        section_heading="3. Methodology",
        section_role="Methodology",
        prev_sentence="We initialized client weights across hospital clusters.",
    )
    diag = {
        "category": "Subject-Verb Agreement",
        "problem_word": "criteria was",
    }

    prompt = build_context_prompt(
        "The criteria was evaluated across all nodes.",
        sentence_ctx=sent_ctx,
        doc_ctx=doc_ctx,
        diagnostic=diag,
    )

    assert "Title: Federated Optimization in Healthcare" in prompt
    assert "Section: 3. Methodology (Methodology)" in prompt
    assert "Preceding Sentence:" in prompt
    assert "Identified Issue: Subject-Verb Agreement involving 'criteria was'" in prompt
    assert "The criteria was evaluated across all nodes." in prompt


def test_rule_guided_synthesizer_fixes_subject_verb_agreement():
    bad = "The criteria was evaluated across five hospitals."
    diag = {"category": "Subject-Verb Agreement", "problem_word": "criteria was"}
    fixed = RuleGuidedSynthesizer.synthesize(bad, diagnostic=diag)

    assert "criteria were" in fixed
    assert fixed.endswith(".")


def test_rule_guided_synthesizer_fixes_irregular_verbs():
    bad = "The researcher writed the evaluation script."
    fixed = RuleGuidedSynthesizer.synthesize(bad)
    assert "wrote" in fixed
    assert "writed" not in fixed


def test_rule_guided_synthesizer_fixes_model_plurality():
    bad = "The system were evaluated against benchmarks."
    fixed = RuleGuidedSynthesizer.synthesize(bad)
    assert "system was evaluated" in fixed


def test_generate_contextual_correction_preserves_citations():
    bad = "The criteria was tested on the cohort [1] as in (Smith et al., 2020)."
    doc_ctx = DocumentGroundingContext(
        title="Clinical Trial Analysis",
        domain_keywords=["clinical", "cohort"],
    )
    sent_ctx = SentenceContext(
        sentence_idx=1,
        section_heading="Methods",
        section_role="Methodology",
        prev_sentence="Patient records were normalized.",
    )

    result = generate_contextual_correction(
        bad,
        sentence_ctx=sent_ctx,
        doc_ctx=doc_ctx,
        diagnostic={"category": "Subject-Verb Agreement"},
    )

    assert "[1]" in result["replacement_sentence"]
    assert "(Smith et al., 2020)" in result["replacement_sentence"]
    assert "criteria were" in result["replacement_sentence"]
    assert result["grounding_summary"]["section"] == "Methods"
    assert result["grounding_summary"]["has_neighbor_context"] is True
