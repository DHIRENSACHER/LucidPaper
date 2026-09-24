import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "JournalRecommender")))
import keyword_extractor

def test_yake_keyword_extraction():
    text = (
        "Federated learning enables decentralized training on mobile devices without centralizing user data. "
        "We introduce a differential privacy mechanism with gradient compression."
    )
    scores = keyword_extractor.extract_yake_keywords(text, top_k=10)
    assert len(scores) > 0
    # Higher score should be between 0 and 1
    for k, v in scores.items():
        assert 0.0 <= v <= 1.0
    assert any("federated" in k or "privacy" in k or "decentralized" in k for k in scores)

def test_tfidf_keyword_extraction():
    text = (
        "Perovskite solar cells demonstrate high power conversion efficiency. "
        "Titanium carbide MXene nanosheets passivate surface defects and enhance stability."
    )
    scores = keyword_extractor.extract_tfidf_keywords(text, top_k=10)
    assert len(scores) > 0
    for k, v in scores.items():
        assert 0.0 <= v <= 1.0

def test_hybrid_pipeline_without_embedder():
    title = "Multi-Scale Attention U-Net for Brain Lesion Segmentation"
    abstract = (
        "Accurate delineation of brain lesions from magnetic resonance imaging (MRI) is essential "
        "for surgical planning. We propose a multi-scale attention-gated 3D U-Net architecture. "
        "Evaluated on BraTS benchmark, our network achieves a Dice score of 0.892."
    )
    results = keyword_extractor.extract_hybrid_keywords(title, abstract, embedder=None, top_k=15)
    assert len(results) > 0
    assert len(results) <= 15
    for item in results:
        assert "text" in item
        assert "weight" in item
        assert "size" in item
        assert "category" in item
        assert 14 <= item["size"] <= 42

    texts = [r["text"] for r in results]
    assert any("u-net" in t or "attention" in t or "segmentation" in t or "lesions" in t for t in texts)

def test_hybrid_pipeline_with_mock_embedder():
    import numpy as np

    class MockEmbedder:
        def encode(self, texts, convert_to_numpy=True):
            # Deterministic mock vectors
            return np.ones((len(texts), 32), dtype=np.float32)

    title = "CRISPR-Cas9 Off-Target Cleavage Prediction"
    abstract = "We present deep neural networks for predicting in vivo off-target cleavage."

    results = keyword_extractor.extract_hybrid_keywords(title, abstract, embedder=MockEmbedder(), top_k=5)
    assert len(results) > 0
    assert results[0]["semantic_score"] is not None
