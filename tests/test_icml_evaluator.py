import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "JournalRecommender")))
import icml_evaluator

def test_high_quality_paper_evaluation():
    title = "Multi-Scale Attention U-Net for Automated Segmentation of Brain Lesions in High-Resolution MRI Scans"
    abstract = (
        "Accurate delineation of brain lesions from multi-modal magnetic resonance imaging (MRI) is essential "
        "for neurological diagnosis, surgical planning, and treatment monitoring. However, manual annotation is "
        "labor-intensive and prone to inter-observer variability. In this work, we propose a multi-scale attention-gated "
        "3D U-Net architecture designed to capture both fine morphological details and global context across disparate "
        "lesion volumes. The model integrates channel-spatial attention gates that suppress irrelevant background regions "
        "while emphasizing salient pathological tissue. Evaluated on the BraTS multi-institutional clinical benchmark, "
        "our network achieves an average Dice similarity coefficient of 0.892 for whole tumor segmentation and 0.841 "
        "for active tumor cores, significantly outperforming standard volumetric convolutional baselines with reduced "
        "computational overhead. Code and trained models are open-source and publicly available."
    )

    result = icml_evaluator.evaluate_paper(title, abstract)

    assert result["overall_score"] >= 7.0
    assert "Accept" in result["decision"]
    assert result["confidence"] >= 3
    assert len(result["radar_data"]) == 5
    assert result["dimensions"]["empirical"]["score"] >= 7.0
    assert result["dimensions"]["clarity"]["score"] >= 7.0
    assert len(result["strengths"]) > 0
    assert any("Dice" in str(chk) or "Benchmark" in str(chk) for chk in result["checklist"])

def test_low_quality_paper_evaluation():
    title = "Deep Learning Study"
    abstract = (
        "In recent years deep learning is very interesting. We did experiments to see if it works. "
        "It is a game-changer and revolutionary."
    )

    result = icml_evaluator.evaluate_paper(title, abstract)

    assert result["overall_score"] < 6.0
    assert "Reject" in result["decision"]
    assert any("cliché" in w.lower() or "brief" in w.lower() or "empirical" in w.lower() for w in result["weaknesses"])
    # Check that warning or fail was issued in checklist
    statuses = [c["status"] for c in result["checklist"]]
    assert "warning" in statuses or "fail" in statuses

def test_empty_input_handling():
    with pytest.raises(ValueError):
        icml_evaluator.evaluate_paper("", "")

def test_readability_metrics():
    text = "Machine learning algorithms optimize mathematical objectives to learn representations from empirical observations."
    stats = icml_evaluator.compute_readability(text)
    assert stats["word_count"] > 5
    assert stats["sentence_count"] >= 1
    assert 0 <= stats["flesch_reading_ease"] <= 100
