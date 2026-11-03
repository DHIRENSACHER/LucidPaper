"""
Unit tests for Whole-Paper Context & Grounding Engine (Phase 1).
"""
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

import pytest
from paper_grounding import (
    AnchorShield,
    DocumentGroundingContext,
    SentenceContext,
    build_document_grounding_from_sections,
    build_text_grounding,
    classify_section_role,
    extract_domain_keyphrases,
)


def test_anchor_shield_preserves_bracketed_and_paren_citations():
    raw = "As observed in [1] and prior work (Smith et al., 2020), results are consistent with [2, 4]."
    shielded, anchor_map = AnchorShield.shield(raw)

    assert "[1]" not in shielded
    assert "(Smith et al., 2020)" not in shielded
    assert "[2, 4]" not in shielded
    assert "__REF_0__" in shielded
    assert "__CITE_0__" in shielded
    assert "__REF_1__" in shielded

    # Unshield
    restored = AnchorShield.unshield(shielded, anchor_map)
    assert restored == raw


def test_anchor_shield_preserves_math_percentages_and_crossrefs():
    raw = "According to Eq. (1) and Fig. 2, the EER dropped to 1.5% with p < 0.05."
    shielded, anchor_map = AnchorShield.shield(raw)

    assert "Eq. (1)" not in shielded
    assert "Fig. 2" not in shielded
    assert "1.5%" not in shielded
    assert "p < 0.05" not in shielded

    restored = AnchorShield.unshield(shielded, anchor_map)
    assert restored == raw


def test_classify_section_role():
    assert classify_section_role("Abstract") == "Abstract"
    assert classify_section_role("1. Introduction and Background") == "Introduction"
    assert classify_section_role("3. Proposed Neural Architecture") == "Methodology"
    assert classify_section_role("4. Experimental Results and Analysis") == "Evaluation / Results"
    assert classify_section_role("5. Conclusion and Future Work") == "Conclusion"
    assert classify_section_role("Overview") == "Body"


def test_extract_domain_keyphrases():
    text = (
        "Federated learning preserves privacy across medical imaging nodes. "
        "DistilBERT sequence classification performs well on decentralized electronic health records. "
        "The neural network optimizes communication bandwidth."
    )
    keywords = extract_domain_keyphrases(text, top_k=5)
    assert len(keywords) > 0
    # Check that common stopwords were omitted
    for kw in keywords:
        assert kw not in {"the", "and", "in", "on", "across"}


def test_build_text_grounding():
    sentences = [
        "A Study of Federated Learning.",
        "Federated learning protects user privacy.",
        "The model were trained across five hospital nodes.",
        "Accuracy improved significantly."
    ]
    grounding = build_text_grounding(sentences)

    assert len(grounding.sentence_contexts) == 4
    ctx1 = grounding.get_context_for_index(1)
    assert ctx1 is not None
    assert ctx1.prev_sentence == sentences[0]
    assert ctx1.next_sentence == sentences[2]
    assert ctx1.section_role == "Body"

    ctx2 = grounding.get_context_for_index(2)
    assert ctx2.prev_sentence == sentences[1]
    assert ctx2.next_sentence == sentences[3]


def test_build_document_grounding_from_sections():
    sections = [
        {
            "heading": "Abstract",
            "page": 1,
            "sentences": ["This paper examines privacy-preserving federated models."],
        },
        {
            "heading": "3. Methodology",
            "page": 2,
            "sentences": [
                "We initialize the global transformer weights.",
                "The criteria is evaluated across client clusters.",
                "Communication rounds terminate at convergence.",
            ],
        },
    ]

    grounding, flat = build_document_grounding_from_sections(sections, title="Federated Systems")

    assert grounding.title == "Federated Systems"
    assert grounding.abstract == "This paper examines privacy-preserving federated models."
    assert len(flat) == 4

    # Sentence index 2 is "The criteria is evaluated across client clusters."
    ctx = grounding.get_context_for_index(2)
    assert ctx is not None
    assert ctx.section_heading == "3. Methodology"
    assert ctx.section_role == "Methodology"
    assert ctx.page == 2
    assert ctx.prev_sentence == "We initialize the global transformer weights."
    assert ctx.next_sentence == "Communication rounds terminate at convergence."
