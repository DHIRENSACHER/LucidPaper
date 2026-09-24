"""
Hybrid Keyword & Topic Extractor for LucidPaper
Implements the hybrid extraction pipeline proposed in the SPIT Sem V Mini Project:
Combines YAKE (statistical multi-word keywords), TF-IDF (term frequency-inverse document frequency),
and Sentence-Transformers (semantic vector cosine similarity re-ranking).
Formats output for interactive Word Cloud visualization.
"""

import math
import re
from collections import Counter
from typing import List, Dict, Optional, Any

import numpy as np

# Optional imports with graceful fallbacks
try:
    import yake
    HAS_YAKE = True
except ImportError:
    HAS_YAKE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# Academic domain stop words & generic terms to filter out
ACADEMIC_STOPWORDS = {
    "paper", "presents", "proposed", "propose", "study", "approach", "method", "author",
    "authors", "work", "result", "results", "based", "using", "used", "shows", "demonstrates",
    "achieves", "provides", "system", "systems", "we", "in this work", "in this paper",
    "furthermore", "however", "moreover", "respectively", "experimental", "experiments"
}

CATEGORY_KEYWORDS = {
    "Methodology": ["model", "architecture", "algorithm", "network", "framework", "transformer", "u-net", "resnet", "learning", "neural", "autoencoder", "protocol", "optimization", "pipeline"],
    "Empirical / Metric": ["benchmark", "accuracy", "dice", "f1", "precision", "recall", "auc", "latency", "throughput", "baseline", "evaluation", "score", "dataset", "error"],
    "Application / Domain": ["medical", "mri", "iot", "solar", "crispr", "genomic", "brain", "security", "cryptographic", "energy", "clinical", "disease", "hardware", "privacy"],
}


def _classify_category(phrase: str) -> str:
    """Classify extracted keyphrase into thematic category for colored word clouds."""
    phrase_lower = phrase.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in phrase_lower for kw in keywords):
            return category
    return "General"


def extract_yake_keywords(text: str, top_k: int = 30, max_ngram_size: int = 3) -> Dict[str, float]:
    """
    Extract multi-word keyphrases using YAKE.
    Normalizes YAKE scores such that higher score (0 to 1) means higher importance.
    """
    if not HAS_YAKE:
        # Fallback simple n-gram frequency
        return _fallback_ngram_extract(text, top_k, max_ngram_size)

    try:
        kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=max_ngram_size,
            dedupLim=0.85,
            dedupFunc='seqm',
            windowsSize=2,
            top=top_k
        )
        raw_keywords = kw_extractor.extract_keywords(text)
        # YAKE score: lower is better (0 is optimal). Convert to normalized score: 1 / (1 + raw)
        scores = {}
        for phrase, score in raw_keywords:
            cleaned = phrase.strip().lower()
            if cleaned and cleaned not in ACADEMIC_STOPWORDS and len(cleaned) > 2:
                scores[cleaned] = round(1.0 / (1.0 + float(score)), 4)
        return scores
    except Exception as e:
        print(f"YAKE extraction error: {e}")
        return _fallback_ngram_extract(text, top_k, max_ngram_size)


def extract_tfidf_keywords(text: str, top_k: int = 30, max_ngram_size: int = 3) -> Dict[str, float]:
    """
    Extract key terms using TF-IDF n-grams weighted across text sentences.
    """
    if not HAS_SKLEARN:
        return _fallback_ngram_extract(text, top_k, max_ngram_size)

    try:
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 10]
        if len(sentences) < 2:
            sentences = [text, text]

        vectorizer = TfidfVectorizer(
            ngram_range=(1, max_ngram_size),
            stop_words='english',
            max_features=top_k * 2
        )
        tfidf_matrix = vectorizer.fit_transform(sentences)
        feature_names = vectorizer.get_feature_names_out()
        mean_scores = tfidf_matrix.toarray().mean(axis=0)

        scores = {}
        for phrase, score in zip(feature_names, mean_scores):
            cleaned = phrase.strip().lower()
            if cleaned and cleaned not in ACADEMIC_STOPWORDS and len(cleaned) > 2:
                scores[cleaned] = round(float(score), 4)

        # Normalize max to 1.0
        max_val = max(scores.values()) if scores else 1.0
        if max_val > 0:
            for k in scores:
                scores[k] = round(scores[k] / max_val, 4)

        return scores
    except Exception as e:
        print(f"TF-IDF extraction error: {e}")
        return _fallback_ngram_extract(text, top_k, max_ngram_size)


def _fallback_ngram_extract(text: str, top_k: int = 20, max_ngram_size: int = 3) -> Dict[str, float]:
    """Pure Python frequency-based n-gram extractor as resilient fallback."""
    words = [w.lower() for w in re.findall(r'\b[a-zA-Z0-9_-]+\b', text) if len(w) > 2 and w.lower() not in ACADEMIC_STOPWORDS]
    counts = Counter()
    for n in range(1, max_ngram_size + 1):
        for i in range(len(words) - n + 1):
            ngram = " ".join(words[i:i + n])
            counts[ngram] += 1

    most_common = counts.most_common(top_k)
    max_count = most_common[0][1] if most_common else 1
    return {k: round(v / max_count, 4) for k, v in most_common}


def rank_phrases_semantically(
    phrases: List[str],
    full_text: str,
    embedder: Any
) -> Dict[str, float]:
    """
    Compute cosine similarity between each candidate phrase and the entire paper context
    using SentenceTransformer embeddings.
    """
    if not embedder or not phrases:
        return {p: 0.5 for p in phrases}

    try:
        # Encode full text
        doc_emb = embedder.encode([full_text], convert_to_numpy=True)
        # Encode all candidate phrases
        phrase_embs = embedder.encode(phrases, convert_to_numpy=True)

        # L2 normalize
        doc_norm = doc_emb / (np.linalg.norm(doc_emb, axis=1, keepdims=True) + 1e-10)
        phrase_norms = phrase_embs / (np.linalg.norm(phrase_embs, axis=1, keepdims=True) + 1e-10)

        # Cosine similarity
        sims = np.dot(phrase_norms, doc_norm.T).flatten()

        # Map to 0-1
        scores = {}
        for p, s in zip(phrases, sims):
            scores[p] = round(float(max(0.0, s)), 4)
        return scores
    except Exception as e:
        print(f"Semantic re-ranking notice: {e}")
        return {p: 0.5 for p in phrases}


def extract_hybrid_keywords(
    title: str,
    abstract: str,
    embedder: Any = None,
    top_k: int = 25,
    max_ngram_size: int = 3
) -> List[Dict[str, Any]]:
    """
    Full Hybrid Keyword Extraction Pipeline:
    1. YAKE extraction (statistical patterns & n-grams)
    2. TF-IDF extraction (corpus frequency)
    3. Sentence-Transformer Semantic Cosine Re-ranking
    4. Merging and dynamic weighting
    5. Formatting for Interactive Word Cloud
    """
    full_text = f"{title}. {abstract}".strip()
    if not full_text or len(full_text) < 10:
        return []

    # 1. YAKE
    yake_scores = extract_yake_keywords(full_text, top_k=top_k * 2, max_ngram_size=max_ngram_size)

    # 2. TF-IDF
    tfidf_scores = extract_tfidf_keywords(full_text, top_k=top_k * 2, max_ngram_size=max_ngram_size)

    # 3. Union of candidates
    candidate_phrases = list(set(list(yake_scores.keys()) + list(tfidf_scores.keys())))
    # Filter out single-character or overly trivial terms
    candidate_phrases = [p for p in candidate_phrases if len(p) >= 3 and p not in ACADEMIC_STOPWORDS]

    if not candidate_phrases:
        return []

    # 4. Semantic Re-ranking
    semantic_scores = rank_phrases_semantically(candidate_phrases, full_text, embedder) if embedder else {}

    # 5. Composite Scoring
    # Weights: YAKE=0.35, TF-IDF=0.25, Semantic=0.40 (or 0.6 / 0.4 if embedder unavailable)
    hybrid_list = []
    has_semantic = bool(semantic_scores)

    for phrase in candidate_phrases:
        y_score = yake_scores.get(phrase, 0.0)
        t_score = tfidf_scores.get(phrase, 0.0)
        s_score = semantic_scores.get(phrase, 0.5)

        if has_semantic:
            final_weight = (0.35 * y_score) + (0.25 * t_score) + (0.40 * s_score)
        else:
            final_weight = (0.60 * y_score) + (0.40 * t_score)

        final_weight = round(final_weight, 4)
        category = _classify_category(phrase)

        # Count occurrences in text
        occurrence_count = len(re.findall(r'\b' + re.escape(phrase) + r'\b', full_text, re.IGNORECASE))
        occurrence_count = max(1, occurrence_count)

        hybrid_list.append({
            "text": phrase,
            "weight": final_weight,
            "yake_score": y_score,
            "tfidf_score": t_score,
            "semantic_score": s_score if has_semantic else None,
            "count": occurrence_count,
            "category": category,
        })

    # Sort descending by composite weight
    hybrid_list.sort(key=lambda x: x["weight"], reverse=True)
    top_results = hybrid_list[:top_k]

    # Normalize font size for Word Cloud rendering (size scale: 14px to 42px)
    if top_results:
        max_w = top_results[0]["weight"]
        min_w = top_results[-1]["weight"]
        spread = max(1e-4, max_w - min_w)

        for item in top_results:
            normalized_rel = (item["weight"] - min_w) / spread
            # Font size between 14 and 42
            item["size"] = int(14 + (normalized_rel * 28))

    return top_results
