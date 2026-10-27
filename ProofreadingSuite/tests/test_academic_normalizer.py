"""
Unit and integration tests for the Academic Normalizer and Citation Sanitizer.
Verifies that:
1. Citations ([2], [11]) and metrics (1.5%) are sanitized correctly.
2. User's target sentences evaluate to ACCEPTABLE rather than false positive ERROR.
3. Genuine grammatical errors with citations are still correctly flagged as ERROR.
4. Attribution never highlights citation numbers or statistical metrics.
"""
from pathlib import Path
import sys

SUITE_DIR = Path(__file__).resolve().parent.parent
if sys.path[0] != str(SUITE_DIR):
    sys.path.insert(0, str(SUITE_DIR))

import pytest
from academic_normalizer import (
    filter_academic_attributions,
    is_academic_noise_token,
    sanitize_academic_sentence,
)
from app import analyze_sentences, app, get_model


def test_sanitize_bracketed_citations():
    s = "Recent work has demonstrated high efficiency [2], [11]."
    clean = sanitize_academic_sentence(s)
    assert clean == "Recent work has demonstrated high efficiency."

    s_range = "Prior literature established this foundation [1-4]."
    assert sanitize_academic_sentence(s_range) == "Prior literature established this foundation."

    s_multi = "Several implementations were surveyed [1, 3, 5]."
    assert sanitize_academic_sentence(s_multi) == "Several implementations were surveyed."


def test_sanitize_parenthetical_citations():
    s = "This was explored in detail (Smith et al., 2020)."
    assert sanitize_academic_sentence(s) == "This was explored in detail."

    s_double = "Various models were introduced (Jones, 2019; Doe & Smith, 2021)."
    assert sanitize_academic_sentence(s_double) == "Various models were introduced."


def test_sanitize_metrics_and_percentages():
    s = "The model achieved superior results at EER below 1.5%."
    clean = sanitize_academic_sentence(s)
    assert "1.5%" not in clean
    assert "EER below" not in clean

    s_acc = "The network attained an accuracy of 98.5%."
    clean_acc = sanitize_academic_sentence(s_acc)
    assert "98.5%" not in clean_acc


def test_sanitize_model_codes():
    s = "We evaluated ResNet-34 and ResNet-50 models on the benchmark."
    clean = sanitize_academic_sentence(s)
    assert "ResNet-34" not in clean
    assert "ResNet-50" not in clean
    assert "ResNet models" in clean


def test_is_academic_noise_token():
    # Academic noise tokens
    assert is_academic_noise_token("2") is True
    assert is_academic_noise_token("11") is True
    assert is_academic_noise_token("[2],") is True
    assert is_academic_noise_token("[11].") is True
    assert is_academic_noise_token("1.5%") is True
    assert is_academic_noise_token("EER") is True
    assert is_academic_noise_token("<") is True
    assert is_academic_noise_token("p<0.05") is True

    # Natural language tokens
    assert is_academic_noise_token("biometric") is False
    assert is_academic_noise_token("authentication") is False
    assert is_academic_noise_token("sitted") is False
    assert is_academic_noise_token("below") is False


def test_filter_academic_attributions():
    sample_attrs = [
        {"word": "The", "attribution": -0.1, "importance": 0.0},
        {"word": "biometric", "attribution": 0.25, "importance": 0.5},
        {"word": "2", "attribution": 0.50, "importance": 1.0},
        {"word": "11", "attribution": 0.45, "importance": 0.9},
    ]
    filtered = filter_academic_attributions(sample_attrs)

    # Citations 2 and 11 must be suppressed to 0.0
    for item in filtered:
        if item["word"] in ["2", "11"]:
            assert item["attribution"] == 0.0
            assert item["importance"] == 0.0

    # Natural word 'biometric' must now be re-normalized to 1.0
    bio = next(item for item in filtered if item["word"] == "biometric")
    assert bio["importance"] == 1.0


@pytest.mark.skipif(get_model()[1] is None, reason="Federated model not available")
def test_user_target_sentence_1_acceptable():
    s1 = (
        "Recent integrations of biometric authentication with hardware-isolated cryptography "
        "have balanced clinical efficiency with regulatory privacy [2], [11]."
    )
    results = analyze_sentences([s1])
    assert len(results) == 1
    assert results[0]["verdict"] == "acceptable"
    assert results[0]["sentence"] == s1


@pytest.mark.skipif(get_model()[1] is None, reason="Federated model not available")
def test_user_target_sentence_2_acceptable():
    s2 = (
        "Deep learning architectures have transformed biometric authentication, with ResNet-34 "
        "and ResNet-50 models extracting hierarchical fingerprint embeddings capturing minutiae "
        "distributions and ridge topology at EER below 1.5% [6], [12]."
    )
    results = analyze_sentences([s2])
    assert len(results) == 1
    assert results[0]["verdict"] == "acceptable"
    assert results[0]["sentence"] == s2


@pytest.mark.skipif(get_model()[1] is None, reason="Federated model not available")
def test_genuine_error_with_citations_still_caught():
    err_sentence = "The authors sitted down [2], [11]."
    results = analyze_sentences([err_sentence])
    assert len(results) == 1
    res = results[0]
    assert res["verdict"] == "error"
    assert res["reasoning"] is not None
    assert res["reasoning"]["problem_word"] == "sitted"
    assert "2" not in res["reasoning"].get("top_influential_tokens", [])
    assert "11" not in res["reasoning"].get("top_influential_tokens", [])


def test_api_proofread_with_citations():
    client = app.test_client()
    text = (
        "Recent integrations of biometric authentication with hardware-isolated cryptography "
        "have balanced clinical efficiency with regulatory privacy [2], [11]."
    )
    resp = client.post("/api/proofread", json={"text": text})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["summary"]["flagged_sentences"] == 0
    assert data["results"][0]["verdict"] == "acceptable"
