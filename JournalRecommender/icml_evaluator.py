"""
ICML Paper Rating & Review Engine for LucidPaper
Evaluates research manuscripts across standardized ICML / NeurIPS reviewer dimensions:
1. Clarity & Presentation
2. Novelty & Originality
3. Technical Quality & Soundness
4. Empirical Rigor & Reproducibility
5. Significance & Community Impact
"""

import math
import re
from typing import Dict, List, Optional, Tuple

# Pre-compiled pattern dictionaries for ICML dimensions

NOVELTY_MARKERS = [
    r"\bwe (?:propose|introduce|present|develop|design|formulate|demonstrate)\b",
    r"\b(?:novel|new|innovative|unique|custom) (?:architecture|framework|approach|algorithm|method|model|paradigm|loss|mechanism|strategy|technique)\b",
    r"\bfirst (?:systematic|study|time|work|attempt|benchmark|to demonstrate|to propose)\b",
    r"\bunprecedented\b",
    r"\bkey innovation\b",
    r"\bnew (?:formulation|perspective|direction|benchmark|dataset)\b",
    r"\bstate-of-the-art\b",
    r"\bsota\b",
    r"\b(?:outperform|surpass|exceed)(?:s|ing|ed)?\b",
    r"\b(?:significantly|substantially) (?:improves?|advances?|outperforms?|enhances?|reduces?)\b",
    r"\baddress(?:es)? (?:the|a) fundamentally (?:unresolved|open) challenge\b"
]

SOUNDNESS_MARKERS = [
    r"\b(?:convergence|theorems?|lemmas?|proofs?|bounds?|complexity)\b",
    r"\b(?:loss function|objective function|optimization|regulariz(?:ation|er)|gradient|backpropagation)\b",
    r"\b(?:probabilit(?:y|istic)|stochastic|bayesian|markov|distribution)\b",
    r"\b(?:formulation|mathematical|formal(?:ly|ism)|theoretical(?:ly)?)\b",
    r"\b(?:guarantee|convex(?:ity)?|lipschitz|eigenvalue|hessian)\b",
    r"\b(?:algorithm|pseudocode|computational complexity|big-o|runtime|complexity bound)\b",
    r"\b(?:architecture|parameter(?:ized|s)?|hyperparameter|latent space)\b",
    r"\b(?:attention(?:-gated|-mechanism)?|convolutional|u-net|resnet|transformer|encoder|decoder|recurrent|autoencoder|neural network)\b",
    r"\b(?:representation|embedding|latent|manifold|projection|feature maps?|normalization|segmentation|layer)\b"
]

EMPIRICAL_MARKERS = [
    r"\b(?:benchmark|dataset|evaluation|experiment(?:s|al)?|empirical(?:ly)?)\b",
    r"\b(?:baseline|ablation (?:study|experiments?)|comparative study)\b",
    r"\b(?:accuracy|precision|recall|f1[- ]score|auc|auprc|auroc|dice|bleu|rouge|perplexity|mse|mae|rmse)\b",
    r"\b(?:statistically significant|p[- ]value|\bp\s*<\s*0\.0[0-9]+|\b\+\/[-–]|\b±)\b",
    r"\b(?:confidence interval|standard deviation|error bars?)\b",
    r"\b(?:imagenet|cifar|glue|squad|mnist|coco|brats|wikitext|mimic|librispeech|mmlu)\b",
    r"\b(?:cross-validation|k-fold|validation set|test set)\b"
]

REPRODUCIBILITY_MARKERS = [
    r"\b(?:code (?:is|will be) (?:available|released|provided|open-sourced?))\b",
    r"\bgithub\.com\b",
    r"\bopen[- ]source\b",
    r"\breproducib(?:ility|le)\b",
    r"\b(?:repository|artifact|implementation)\b",
    r"\b(?:supplementary material|appendix)\b",
    r"\b(?:random seed|hyperparameters? (?:details|configurations?|tuning))\b"
]

IMPACT_MARKERS = [
    r"\b(?:real-world|practical|deployment|scalable|scalability|efficiency|throughput|latency)\b",
    r"\b(?:cross-domain|broad(?:ly)? applicable|generaliz(?:e|ation)|foundational)\b",
    r"\b(?:clinical|healthcare|biomedical|diagnosis|monitoring|treatment)\b",
    r"\b(?:downstream tasks?|commercial|industry|production|workflow)\b",
    r"\b(?:energy efficient|memory footprint|carbon footprint|edge device|computational overhead)\b",
    r"\b(?:privacy-preserving|ethical|safety|interpretability|fairness)\b"
]

CLICHE_PHRASES = [
    r"\bvery interesting\b",
    r"\bin recent years\b",
    r"\bmore and more\b",
    r"\bas we all know\b",
    r"\bgame-changer\b",
    r"\brevolutionary\b",
    r"\bgroundbreaking\b"
]


def _count_syllables(word: str) -> int:
    """Heuristic syllable counter for Flesch Reading Ease."""
    word = word.lower().strip()
    if len(word) <= 3:
        return 1
    word = re.sub(r'(?:[^laeiouy]|ed|es|e)$', '', word)
    word = re.sub(r'^y', '', word)
    matches = re.findall(r'[aeiouy]{1,2}', word)
    return max(1, len(matches))


def compute_readability(text: str) -> Dict[str, float]:
    """Calculate Flesch Reading Ease and text structure stats."""
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 0]
    words = re.findall(r'\b[a-zA-Z0-9_-]+\b', text)
    num_sentences = max(1, len(sentences))
    num_words = max(1, len(words))

    avg_sentence_len = num_words / num_sentences
    total_syllables = sum(_count_syllables(w) for w in words)
    avg_syllables_per_word = total_syllables / num_words

    # Flesch Reading Ease formula
    flesch_score = 206.835 - (1.015 * avg_sentence_len) - (84.6 * avg_syllables_per_word)
    flesch_score = max(0.0, min(100.0, flesch_score))

    # Determine academic reading category
    if flesch_score < 25:
        flow_category = "Dense / Highly Academic (typical for math/physics)"
    elif flesch_score <= 45:
        flow_category = "Ideal Scholarly Standard (ICML/NeurIPS level)"
    elif flesch_score <= 65:
        flow_category = "Clear & Accessible"
    else:
        flow_category = "Informal / May lack academic precision"

    return {
        "word_count": num_words,
        "sentence_count": num_sentences,
        "avg_sentence_len": round(avg_sentence_len, 1),
        "flesch_reading_ease": round(flesch_score, 1),
        "academic_readability": flow_category,
    }


def evaluate_clarity(title: str, abstract: str, stats: dict) -> Tuple[float, str, List[dict]]:
    """Evaluate Clarity & Presentation (1-10 scale)."""
    score = 7.0
    feedback_notes = []
    checklist = []

    # 1. Title evaluation
    title_words = len(title.split())
    if 5 <= title_words <= 18:
        score += 0.5
        checklist.append({"item": "Title conciseness and informativeness", "status": "pass", "detail": f"{title_words} words (ideal length 5-18 words)"})
    elif title_words < 5:
        score -= 0.8
        feedback_notes.append("Title is very brief; consider including key method and application domain.")
        checklist.append({"item": "Title conciseness and informativeness", "status": "warning", "detail": "Too short (<5 words)"})
    else:
        score -= 0.5
        feedback_notes.append("Title is overly long; consider tightening for impact.")
        checklist.append({"item": "Title conciseness and informativeness", "status": "warning", "detail": f"Overly long ({title_words} words)"})

    # 2. Abstract word count (Standard ICML: 150-300 words)
    word_count = stats["word_count"]
    if 130 <= word_count <= 350:
        score += 0.8
        checklist.append({"item": "Abstract length specification", "status": "pass", "detail": f"{word_count} words (well-proportioned for top venues)"})
    elif word_count < 100:
        score -= 1.8
        feedback_notes.append(f"Abstract is too brief ({word_count} words). Top conferences expect comprehensive problem, method, and empirical summaries (150-250 words).")
        checklist.append({"item": "Abstract length specification", "status": "fail", "detail": f"Under 100 words ({word_count})"})
    elif word_count > 400:
        score -= 0.7
        feedback_notes.append(f"Abstract is lengthy ({word_count} words) and may exceed conference word limits.")
        checklist.append({"item": "Abstract length specification", "status": "warning", "detail": f"{word_count} words (exceeds typical conference limit)"})

    # 3. Sentence length distribution
    avg_len = stats["avg_sentence_len"]
    if 16 <= avg_len <= 32:
        score += 0.5
        checklist.append({"item": "Syntactic balance & sentence length", "status": "pass", "detail": f"Average {avg_len} words/sentence"})
    elif avg_len > 35:
        score -= 0.8
        feedback_notes.append(f"Average sentence length is high ({avg_len} words). Dense compound sentences impair readability for international reviewers.")
        checklist.append({"item": "Syntactic balance & sentence length", "status": "warning", "detail": f"Heavy compound sentences ({avg_len} wps)"})
    else:
        checklist.append({"item": "Syntactic balance & sentence length", "status": "pass", "detail": f"{avg_len} words/sentence"})

    # 4. Abstract structural progression (Problem, Method, Result)
    text_lower = abstract.lower()
    has_problem = bool(re.search(r"\b(challenge|problem|however|crucial|bottleneck|drawback|labor-intensive|lack)\b", text_lower))
    has_method = bool(re.search(r"\b(we propose|we introduce|we present|in this work|our approach|our framework)\b", text_lower))
    has_result = bool(re.search(r"\b(results?|achieves?|demonstrates?|outperforms?|evaluated|experimental|benchmark)\b", text_lower))

    struct_score = sum([has_problem, has_method, has_result])
    if struct_score == 3:
        score += 1.0
        checklist.append({"item": "Tripartite Abstract Structure (Problem → Method → Result)", "status": "pass", "detail": "All 3 narrative pillars detected"})
    elif struct_score == 2:
        checklist.append({"item": "Tripartite Abstract Structure (Problem → Method → Result)", "status": "warning", "detail": "Missing either problem motivation, novel method, or empirical result"})
    else:
        score -= 1.5
        feedback_notes.append("Abstract lacks standard structure. Ensure you explicitly state: 1) the core problem, 2) your novel method, and 3) concrete empirical gains.")
        checklist.append({"item": "Tripartite Abstract Structure (Problem → Method → Result)", "status": "fail", "detail": "Poorly structured narrative"})

    final_score = max(1.0, min(10.0, round(score, 1)))
    feedback = " ".join(feedback_notes) or "High clarity: Abstract follows ideal conference narrative structure with balanced scholarly prose."
    return final_score, feedback, checklist


def evaluate_novelty(abstract: str, full_text: str = "") -> Tuple[float, str, List[dict]]:
    """Evaluate Novelty & Originality (1-10 scale)."""
    content = (abstract + " " + full_text).lower()
    score = 6.0
    feedback_notes = []
    checklist = []

    # Count explicit novelty claims
    detected_markers = [m for m in NOVELTY_MARKERS if re.search(m, content)]
    marker_count = len(detected_markers)

    if marker_count >= 4:
        score += 2.2
        checklist.append({"item": "Explicit Novelty & Contribution Claims", "status": "pass", "detail": f"{marker_count} distinct novelty indicators detected"})
    elif marker_count >= 2:
        score += 1.0
        checklist.append({"item": "Explicit Novelty & Contribution Claims", "status": "pass", "detail": f"{marker_count} novelty markers identified"})
    else:
        score -= 1.5
        feedback_notes.append("Novelty claim is undersold. State explicitly what unique algorithmic, theoretical, or systemic innovation this paper introduces (e.g. 'We propose the first...', 'Our key innovation is...').")
        checklist.append({"item": "Explicit Novelty & Contribution Claims", "status": "warning", "detail": "Few or weak novelty phrases"})

    # Check for cliché or unsubstantiated hype
    detected_cliches = [c for c in CLICHE_PHRASES if re.search(c, content)]
    if detected_cliches:
        score -= 0.6 * len(detected_cliches)
        feedback_notes.append(f"Avoid colloquial or hyperbolic clichés ({', '.join(detected_cliches[:2])}). In top conferences, let benchmark metrics convey significance.")
        checklist.append({"item": "Scholarly Precision vs. Cliché Phrasing", "status": "warning", "detail": f"Detected subjective clichés: {', '.join(detected_cliches)}"})
    else:
        checklist.append({"item": "Scholarly Precision vs. Cliché Phrasing", "status": "pass", "detail": "Objective, scholarly tone preserved"})

    # Differentiate incremental vs methodological novelty
    if re.search(r"\b(first systematic|unprecedented|new paradigm|novel formulation|from scratch)\b", content):
        score += 0.8
        checklist.append({"item": "Pioneering Paradigm Indicator", "status": "pass", "detail": "Introduces new paradigm or foundational formulation"})
    else:
        checklist.append({"item": "Pioneering Paradigm Indicator", "status": "neutral", "detail": "Primarily architectural refinement or integrative application"})

    final_score = max(1.0, min(10.0, round(score, 1)))
    feedback = " ".join(feedback_notes) or "Strong novelty: Clear technological innovation explicitly demarcated from prior literature."
    return final_score, feedback, checklist


def evaluate_soundness(abstract: str, full_text: str = "") -> Tuple[float, str, List[dict]]:
    """Evaluate Technical Quality & Soundness (1-10 scale)."""
    content = (abstract + " " + full_text).lower()
    score = 6.0
    feedback_notes = []
    checklist = []

    # Check algorithmic & mathematical formulation markers
    soundness_hits = [m for m in SOUNDNESS_MARKERS if re.search(m, content)]
    hits_count = len(soundness_hits)

    if hits_count >= 5:
        score += 2.5
        checklist.append({"item": "Theoretical & Methodological Grounding", "status": "pass", "detail": f"{hits_count} formal technical concepts identified"})
    elif hits_count >= 3:
        score += 1.2
        checklist.append({"item": "Theoretical & Methodological Grounding", "status": "pass", "detail": f"{hits_count} technical formulation indicators"})
    else:
        score -= 1.8
        feedback_notes.append("Technical soundness appears under-elaborated. Ensure concrete formulation of objectives, loss terms, optimization algorithms, or architectural blocks.")
        checklist.append({"item": "Theoretical & Methodological Grounding", "status": "warning", "detail": "Few formal mathematical/algorithmic specifications"})

    # Check for formal complexity or convergence
    has_theory = bool(re.search(r"\b(converge|convergence|bound|complexity|\$\\mathcal\{o\}|complexity bound|theorem)\b", content))
    if has_theory:
        score += 0.8
        checklist.append({"item": "Computational Complexity / Theoretical Proofs", "status": "pass", "detail": "Complexity bounds or theoretical guarantees present"})
    else:
        checklist.append({"item": "Computational Complexity / Theoretical Proofs", "status": "neutral", "detail": "No explicit asymptotic complexity or formal theorems stated in abstract"})

    final_score = max(1.0, min(10.0, round(score, 1)))
    feedback = " ".join(feedback_notes) or "High technical rigor: Methodological foundation and algorithmic architecture are well-specified."
    return final_score, feedback, checklist


def evaluate_empirical_rigor(abstract: str, full_text: str = "") -> Tuple[float, str, List[dict]]:
    """Evaluate Empirical Rigor & Reproducibility (1-10 scale)."""
    content = (abstract + " " + full_text).lower()
    score = 5.5
    feedback_notes = []
    checklist = []

    # 1. Baseline comparisons and benchmark markers
    bench_hits = [m for m in EMPIRICAL_MARKERS if re.search(m, content)]
    bench_count = len(bench_hits)

    if bench_count >= 4:
        score += 2.2
        checklist.append({"item": "Benchmark & SOTA Comparison", "status": "pass", "detail": "Multiple empirical benchmarks, metrics, or baselines identified"})
    elif bench_count >= 2:
        score += 1.0
        checklist.append({"item": "Benchmark & SOTA Comparison", "status": "pass", "detail": "Standard experimental validation mentioned"})
    else:
        score -= 1.8
        feedback_notes.append("Empirical validation is weak or unspecified. ICML submissions require rigorous quantitative comparison against competitive recent baselines.")
        checklist.append({"item": "Benchmark & SOTA Comparison", "status": "fail", "detail": "No concrete baseline or quantitative benchmarks specified"})

    # 2. Concrete numeric metrics
    has_numbers = bool(re.search(r"\b(?:[0-9]{1,2}(?:\.[0-9]+)?%|\b0\.[0-9]{2,4}\b|[0-9]+\.[0-9]+x\b)", content))
    if has_numbers:
        score += 0.8
        checklist.append({"item": "Quantitative Empirical Results", "status": "pass", "detail": "Exact quantitative percentage, score, or speedup specified"})
    else:
        score -= 0.8
        feedback_notes.append("No numeric metrics detected in the abstract. Always include 1-2 concrete quantitative milestones (e.g. '+3.4% accuracy', '2.5x speedup').")
        checklist.append({"item": "Quantitative Empirical Results", "status": "warning", "detail": "Lacks specific numerical gain or benchmark scores"})

    # 3. Statistical rigor (error bars, p-values, variance)
    has_stats = bool(re.search(r"(?:±|\+\/[-–]|p\s*<\s*0\.|standard deviation|error bars?|variance|statistically significant)", content))
    if has_stats:
        score += 0.8
        checklist.append({"item": "Statistical Significance & Uncertainty Reporting", "status": "pass", "detail": "Variance, standard deviations, or significance reporting detected"})
    else:
        checklist.append({"item": "Statistical Significance & Uncertainty Reporting", "status": "warning", "detail": "No uncertainty markers (± std, seeds, confidence intervals) in abstract"})

    # 4. Reproducibility & Open Source code
    has_code = bool(re.search(r"\b(code (?:is|will be) (?:available|released|provided|open-sourced?)|github\.com|open[- ]source|supplementary material)\b", content))
    if has_code:
        score += 0.8
        checklist.append({"item": "Reproducibility & Open Code Commitment", "status": "pass", "detail": "Code/dataset repository or supplementary release committed"})
    else:
        score -= 0.4
        feedback_notes.append("Reviewers heavily penalize papers without code availability statements. Consider adding 'Code and checkpoints will be made publicly available'.")
        checklist.append({"item": "Reproducibility & Open Code Commitment", "status": "warning", "detail": "No code release or artifact link detected"})

    final_score = max(1.0, min(10.0, round(score, 1)))
    feedback = " ".join(feedback_notes) or "Strong empirical validation: Quantified benchmark evaluation, baselines, and reproducibility artifacts included."
    return final_score, feedback, checklist


def evaluate_significance(abstract: str, full_text: str = "") -> Tuple[float, str, List[dict]]:
    """Evaluate Significance & Community Impact (1-10 scale)."""
    content = (abstract + " " + full_text).lower()
    score = 6.5
    feedback_notes = []
    checklist = []

    impact_hits = [m for m in IMPACT_MARKERS if re.search(m, content)]
    hits_count = len(impact_hits)

    if hits_count >= 3:
        score += 2.0
        checklist.append({"item": "Broad Practical & Disciplinary Impact", "status": "pass", "detail": "Demonstrates cross-domain applicability, scalability, or deployment relevance"})
    elif hits_count >= 1:
        score += 0.8
        checklist.append({"item": "Broad Practical & Disciplinary Impact", "status": "pass", "detail": "Addresses tangible domain or societal problem"})
    else:
        score -= 0.8
        feedback_notes.append("Community impact is narrow. Emphasize how this methodology generalizes beyond this specific problem or aids downstream researchers.")
        checklist.append({"item": "Broad Practical & Disciplinary Impact", "status": "warning", "detail": "Niche scope; broader community applicability not articulated"})

    final_score = max(1.0, min(10.0, round(score, 1)))
    feedback = " ".join(feedback_notes) or "High potential impact: The proposed contribution offers broad applicability to academic and practical systems."
    return final_score, feedback, checklist


def compute_icml_decision(overall_score: float) -> Tuple[str, str]:
    """Map composite score to standardized ICML acceptance tiers."""
    if overall_score >= 8.5:
        return "Strong Accept (Oral Candidate)", "strong-accept"
    elif overall_score >= 6.5:
        return "Accept (Poster)", "accept"
    elif overall_score >= 5.5:
        return "Borderline Paper", "borderline"
    elif overall_score >= 4.0:
        return "Weak Reject", "weak-reject"
    else:
        return "Strong Reject", "strong-reject"


def compute_confidence(word_count: int, has_full_text: bool) -> int:
    """Determine reviewer confidence score (1 to 5 scale)."""
    if has_full_text and word_count >= 1500:
        return 5  # Thorough inspection of full manuscript
    elif word_count >= 200:
        return 4  # Confident based on complete abstract
    elif word_count >= 120:
        return 3  # Medium confidence (abstract only)
    elif word_count >= 60:
        return 2  # Low-to-medium confidence (sparse abstract)
    else:
        return 1  # Low confidence (minimal text)


def evaluate_paper(title: str, abstract: str, full_text: str = "") -> dict:
    """
    Main evaluation pipeline: processes title, abstract, and optional full text
    along the 5 ICML dimensions and generates a comprehensive reviewer scorecard.
    """
    title = (title or "").strip()
    abstract = (abstract or "").strip()
    full_text = (full_text or "").strip()

    if not title and not abstract:
        raise ValueError("Either title or abstract must be provided for evaluation.")

    # 1. Linguistic & Readability analysis
    readability_stats = compute_readability(abstract)

    # 2. Evaluate 5 ICML Dimensions
    clarity_score, clarity_fb, clarity_chk = evaluate_clarity(title, abstract, readability_stats)
    novelty_score, novelty_fb, novelty_chk = evaluate_novelty(abstract, full_text)
    soundness_score, soundness_fb, soundness_chk = evaluate_soundness(abstract, full_text)
    empirical_score, empirical_fb, empirical_chk = evaluate_empirical_rigor(abstract, full_text)
    significance_score, significance_fb, significance_chk = evaluate_significance(abstract, full_text)

    # 3. Dimension weights based on international ML conference priorities
    weights = {
        "clarity": 0.15,
        "novelty": 0.25,
        "soundness": 0.25,
        "empirical": 0.25,
        "significance": 0.10,
    }

    overall_score = round(
        (clarity_score * weights["clarity"]) +
        (novelty_score * weights["novelty"]) +
        (soundness_score * weights["soundness"]) +
        (empirical_score * weights["empirical"]) +
        (significance_score * weights["significance"]),
        1
    )

    decision_label, decision_badge = compute_icml_decision(overall_score)
    confidence = compute_confidence(readability_stats["word_count"], bool(full_text))

    # 4. Compile Strengths & Weaknesses
    strengths = []
    weaknesses = []

    if clarity_score >= 7.5:
        strengths.append(f"Clear and structured presentation ({clarity_score}/10): {clarity_fb}")
    elif clarity_score < 6.0:
        weaknesses.append(f"Presentation and structure ({clarity_score}/10): {clarity_fb}")

    if novelty_score >= 7.5:
        strengths.append(f"Original contribution ({novelty_score}/10): {novelty_fb}")
    elif novelty_score < 6.0:
        weaknesses.append(f"Novelty justification ({novelty_score}/10): {novelty_fb}")

    if soundness_score >= 7.5:
        strengths.append(f"Technical quality ({soundness_score}/10): {soundness_fb}")
    elif soundness_score < 6.0:
        weaknesses.append(f"Technical formulation ({soundness_score}/10): {soundness_fb}")

    if empirical_score >= 7.5:
        strengths.append(f"Empirical rigor ({empirical_score}/10): {empirical_fb}")
    elif empirical_score < 6.0:
        weaknesses.append(f"Empirical evaluation ({empirical_score}/10): {empirical_fb}")

    if significance_score >= 7.5:
        strengths.append(f"Potential community impact ({significance_score}/10): {significance_fb}")

    # Fallback guarantees
    if not strengths:
        strengths.append("Addresses a relevant technological topic with practical motivation.")
    if not weaknesses and overall_score < 8.5:
        weaknesses.append("Consider providing a public link to the source code and checkpoints to further bolster reproducibility.")

    # 5. Master Checklist
    all_checklists = clarity_chk + novelty_chk + soundness_chk + empirical_chk + significance_chk

    # 6. Structured Output
    return {
        "title": title,
        "abstract": abstract,
        "overall_score": overall_score,
        "decision": decision_label,
        "decision_badge": decision_badge,
        "confidence": confidence,
        "dimensions": {
            "clarity": {
                "label": "Clarity & Presentation",
                "score": clarity_score,
                "weight": weights["clarity"],
                "feedback": clarity_fb,
            },
            "novelty": {
                "label": "Novelty & Originality",
                "score": novelty_score,
                "weight": weights["novelty"],
                "feedback": novelty_fb,
            },
            "soundness": {
                "label": "Technical Quality & Soundness",
                "score": soundness_score,
                "weight": weights["soundness"],
                "feedback": soundness_fb,
            },
            "empirical": {
                "label": "Empirical Rigor & Reproducibility",
                "score": empirical_score,
                "weight": weights["empirical"],
                "feedback": empirical_fb,
            },
            "significance": {
                "label": "Significance & Impact",
                "score": significance_score,
                "weight": weights["significance"],
                "feedback": significance_fb,
            },
        },
        "radar_data": [
            {"axis": "Clarity", "dimension": "Clarity", "score": clarity_score, "full_mark": 10},
            {"axis": "Novelty", "dimension": "Novelty", "score": novelty_score, "full_mark": 10},
            {"axis": "Technical Rigor", "dimension": "Technical Rigor", "score": soundness_score, "full_mark": 10},
            {"axis": "Empirical Rigor", "dimension": "Empirical Rigor", "score": empirical_score, "full_mark": 10},
            {"axis": "Significance", "dimension": "Significance", "score": significance_score, "full_mark": 10},
        ],
        "strengths": strengths,
        "weaknesses": weaknesses,
        "checklist": all_checklists,
        "metrics": readability_stats,
    }
