"""
Unit tests for ProofreadingSuite/reasoning.py.
"""
import pytest
from reasoning import (
    IRREGULAR_VERB_MISTAKES,
    ACADEMIC_STYLE_PATTERNS,
    SUBJECT_VERB_PATTERNS,
    compute_word_attributions,
    diagnose_sentence,
    explain_with_shap,
)


def test_irregular_verb_diagnosis():
    sentence = "The cat sitted on the mat."
    attributions = [
        {"word": "The", "attribution": 0.2, "importance": 0.2},
        {"word": "cat", "attribution": 0.3, "importance": 0.3},
        {"word": "sitted", "attribution": 1.0, "importance": 1.0},
        {"word": "on", "attribution": 0.1, "importance": 0.1},
        {"word": "the", "attribution": 0.0, "importance": 0.0},
        {"word": "mat.", "attribution": 0.1, "importance": 0.1},
    ]
    diag = diagnose_sentence(sentence, attributions)
    assert diag is not None
    assert diag["category"] == "Irregular Verb Morphology"
    assert diag["problem_word"] == "sitted"
    assert "sat" in diag["suggestions"]
    assert "sitted" in diag["top_influential_tokens"]


def test_academic_informal_style_diagnosis():
    sentence = "Prior works basically did a lot of experiments."
    attributions = [
        {"word": "Prior", "attribution": 0.1, "importance": 0.1},
        {"word": "works", "attribution": 0.1, "importance": 0.1},
        {"word": "basically", "attribution": 0.9, "importance": 0.9},
        {"word": "did", "attribution": 0.2, "importance": 0.2},
        {"word": "a", "attribution": 0.8, "importance": 0.8},
        {"word": "lot", "attribution": 0.8, "importance": 0.8},
        {"word": "of", "attribution": 0.8, "importance": 0.8},
        {"word": "experiments.", "attribution": 0.3, "importance": 0.3},
    ]
    diag = diagnose_sentence(sentence, attributions)
    assert diag is not None
    assert diag["category"] in ["Conversational Filler", "Academic Register / Tone"]
    assert len(diag["suggestions"]) > 0


def test_subject_verb_agreement_diagnosis():
    sentence = "The experimental results shows a significant difference."
    attributions = [
        {"word": "The", "attribution": 0.1, "importance": 0.1},
        {"word": "experimental", "attribution": 0.1, "importance": 0.1},
        {"word": "results", "attribution": 0.9, "importance": 0.9},
        {"word": "shows", "attribution": 1.0, "importance": 1.0},
    ]
    diag = diagnose_sentence(sentence, attributions)
    assert diag is not None
    assert diag["category"] == "Subject-Verb Agreement"
    assert any("show" in s for s in diag["suggestions"])


def test_redundancy_diagnosis():
    sentence = "Both institutions collaborate together on this study."
    attributions = [
        {"word": "collaborate", "attribution": 0.8, "importance": 0.8},
        {"word": "together", "attribution": 0.9, "importance": 0.9},
    ]
    diag = diagnose_sentence(sentence, attributions)
    assert diag is not None
    assert diag["category"] == "Redundancy"
    assert "collaborate" in diag["suggestions"]


def test_fallback_synthesis_when_no_explicit_rule_matches():
    sentence = "Complex non-conforming linguistic structure xyz."
    attributions = [
        {"word": "Complex", "attribution": 0.1, "importance": 0.1},
        {"word": "xyz.", "attribution": 0.95, "importance": 0.95},
    ]
    diag = diagnose_sentence(sentence, attributions)
    assert diag is not None
    assert "xyz" in diag["explanation"]
    assert len(diag["top_influential_tokens"]) > 0


def test_empty_input_handling():
    assert diagnose_sentence("", []) is None
    assert compute_word_attributions("", None, None, None) == []


def test_attribution_normalization_fallback():
    # When model is None (offline/test mode)
    result = compute_word_attributions("Test sentence words", None, None, None)
    assert len(result) == 3
    assert result[0]["word"] == "Test"
    assert result[0]["importance"] == 0.0


def test_shap_graceful_handling():
    # When model is None or dummy, explain_with_shap shouldn't crash
    res = explain_with_shap("Simple text", None, None, None)
    assert "available" in res
