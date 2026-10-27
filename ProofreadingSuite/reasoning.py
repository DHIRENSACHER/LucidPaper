"""
Reasoning and Explainability Engine for Federated Proofreading Suite.

Provides:
1. Gradient-Weighted Token & Word Saliency (PyTorch Embedding Gradients).
2. Subword BPE alignment back to natural words.
3. Linguistic Diagnostic Engine for human-readable academic grammar explanations.
4. Optional on-demand SHAP explainer for single-sentence deep inspection.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from academic_normalizer import is_academic_noise_token
except ImportError:
    from .academic_normalizer import is_academic_noise_token

# ==============================================================================
# LINGUISTIC KNOWLEDGE BASES
# ==============================================================================

# Common non-standard or mistaken irregular past tense / participle forms
IRREGULAR_VERB_MISTAKES = {
    "sitted": ("sat", "Irregular Verb Morphology", "Non-standard past tense of 'sit'. Standard form is 'sat'."),
    "goed": ("went", "Irregular Verb Morphology", "Non-standard past tense of 'go'. Standard form is 'went'."),
    "catched": ("caught", "Irregular Verb Morphology", "Non-standard past tense of 'catch'. Standard form is 'caught'."),
    "knowed": ("knew", "Irregular Verb Morphology", "Non-standard past tense of 'know'. Standard form is 'knew'."),
    "writed": ("wrote", "Irregular Verb Morphology", "Non-standard past tense of 'write'. Standard form is 'wrote'."),
    "runned": ("ran", "Irregular Verb Morphology", "Non-standard past tense of 'run'. Standard form is 'ran'."),
    "eated": ("ate", "Irregular Verb Morphology", "Non-standard past tense of 'eat'. Standard form is 'ate'."),
    "teached": ("taught", "Irregular Verb Morphology", "Non-standard past tense of 'teach'. Standard form is 'taught'."),
    "buyed": ("bought", "Irregular Verb Morphology", "Non-standard past tense of 'buy'. Standard form is 'bought'."),
    "bringed": ("brought", "Irregular Verb Morphology", "Non-standard past tense of 'bring'. Standard form is 'brought'."),
    "broadcasted": ("broadcast", "Irregular Verb Morphology", "'Broadcast' is traditionally invariant in the past tense ('broadcast')."),
    "costed": ("cost", "Irregular Verb Morphology", "'Cost' is invariant in past tense ('cost') when denoting price/expense."),
    "cutted": ("cut", "Irregular Verb Morphology", "'Cut' is invariant in past tense ('cut')."),
    "hitted": ("hit", "Irregular Verb Morphology", "'Hit' is invariant in past tense ('hit')."),
    "putted": ("put", "Irregular Verb Morphology", "'Put' is invariant in past tense ('put')."),
    "readed": ("read", "Irregular Verb Morphology", "Past tense of 'read' is spelled 'read' (pronounced /red/)."),
    "shutted": ("shut", "Irregular Verb Morphology", "'Shut' is invariant in past tense ('shut')."),
    "spreaded": ("spread", "Irregular Verb Morphology", "'Spread' is invariant in past tense ('spread')."),
    "choosed": ("chose", "Irregular Verb Morphology", "Non-standard past tense of 'choose'. Standard form is 'chose'."),
    "growed": ("grew", "Irregular Verb Morphology", "Non-standard past tense of 'grow'. Standard form is 'grew'."),
    "speaked": ("spoke", "Irregular Verb Morphology", "Non-standard past tense of 'speak'. Standard form is 'spoke'."),
    "taked": ("took", "Irregular Verb Morphology", "Non-standard past tense of 'take'. Standard form is 'took'."),
    "maked": ("made", "Irregular Verb Morphology", "Non-standard past tense of 'make'. Standard form is 'made'."),
    "finded": ("found", "Irregular Verb Morphology", "Non-standard past tense of 'find'. Standard form is 'found'."),
    "leaded": ("led", "Irregular Verb Morphology", "Past tense of 'lead' is 'led' (not 'leaded' in standard usage)."),
}

# Academic register & tone patterns (informal phrases, cliches, pleonasms)
ACADEMIC_STYLE_PATTERNS = [
    (
        r"\ba lot of\b",
        "Academic Register / Tone",
        "'a lot of' is informal in academic writing.",
        ["numerous", "substantial", "a significant number of"],
    ),
    (
        r"\bkind of\b|\bsort of\b",
        "Vague Qualifier",
        "Conversational hedges weaken precision.",
        ["somewhat", "partially", "to some degree"],
    ),
    (
        r"\bbasically\b|\bactually\b",
        "Conversational Filler",
        "Spoken filler words should be omitted in formal research manuscripts.",
        ["fundamentally", "essentially", "(omit)"],
    ),
    (
        r"\bgame[ -]changer\b|\brevolutionary\b",
        "Sensationalism",
        "Academic writing requires empirical objectivity rather than journalistic buzzwords.",
        ["significant milestone", "notable advance", "substantial improvement"],
    ),
    (
        r"\bcollaborate together\b",
        "Redundancy",
        "'Together' is redundant with 'collaborate'.",
        ["collaborate", "cooperate"],
    ),
    (
        r"\bcompletely eliminate\b",
        "Redundancy",
        "'Completely' is redundant with 'eliminate'.",
        ["eliminate", "remove"],
    ),
    (
        r"\bfuture plans\b",
        "Redundancy",
        "Plans are inherently prospective.",
        ["plans", "future work"],
    ),
    (
        r"\bclose proximity\b",
        "Redundancy",
        "'Proximity' already implies closeness.",
        ["proximity", "closeness"],
    ),
    (
        r"\bvery unique\b",
        "Absolute Modifier",
        "'Unique' is absolute; qualifying it weakens precision.",
        ["unique", "distinct", "rare"],
    ),
    (
        r"\bin order to\b",
        "Wordiness",
        "'In order to' can almost always be streamlined to 'to'.",
        ["to"],
    ),
    (
        r"\bdue to the fact that\b",
        "Wordiness",
        "Overly wordy causal connective.",
        ["because", "since", "as"],
    ),
]

# Subject-verb mismatch heuristics
SUBJECT_VERB_PATTERNS = [
    (
        r"\b(data|criteria|phenomena|results|studies|methods|findings|experiments|analyses)\s+(is|was|has\s+been|shows|proves|indicates)\b",
        "Subject-Verb Agreement",
        "Plural academic noun with singular verb form.",
        ["are", "were", "have been", "show", "prove", "indicate"],
    ),
    (
        r"\b(each|every|either|neither|one)\s+of\s+the\s+\w+\s+(are|were|have)\b",
        "Subject-Verb Agreement",
        "Singular indefinite pronoun governing prepositional plural should take a singular verb.",
        ["is", "was", "has"],
    ),
    (
        r"\b(there|here)\s+(is|was)\s+(\d+|\w+s)\b",
        "Subject-Verb Agreement",
        "Inverted existential construction with plural post-verbal subject.",
        ["there are", "there were"],
    ),
]


# ==============================================================================
# GRADIENT-WEIGHTED TOKEN SALIENCY
# ==============================================================================

def compute_word_attributions(
    sentence: str,
    model: Any,
    tokenizer: Any,
    device: Any,
    target_class: int = 0,
) -> List[Dict[str, Any]]:
    """
    Computes exact embedding gradient attributions for words in the sentence.

    Target class 0 corresponds to 'error' (CoLA unacceptable).
    Positive attribution indicates the word pushed the model toward this class.
    Attributions are normalized to [0.0, 1.0] for UI heatmap opacity.
    """
    if model is None or tokenizer is None or not sentence.strip():
        # Fallback for when model is unavailable
        words = sentence.split()
        return [{"word": w, "attribution": 0.0, "importance": 0.0} for w in words]

    # Tokenize input
    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=64,
        return_offsets_mapping=True,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    offset_mapping = inputs["offset_mapping"][0].cpu().numpy()

    # Forward pass with embedding gradient retention
    embed_layer = model.distilbert.embeddings.word_embeddings
    embeds = embed_layer(input_ids)
    embeds.retain_grad()

    outputs = model(inputs_embeds=embeds, attention_mask=attention_mask)
    logits = outputs.logits
    target_logit = logits[0, target_class]
    target_logit.backward()

    # Saliency via Gradient * Input (first-order Taylor approximation)
    grads = embeds.grad[0]  # (seq_len, hidden_dim)
    token_saliency = (grads * embeds[0]).sum(dim=-1).detach().cpu().numpy()

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

    # Map subword tokens back to original sentence words using character offsets
    word_attributions = []
    text = sentence

    # Group tokens by whitespace-separated words in original text
    orig_words = []
    for match in re.finditer(r"\S+", text):
        orig_words.append((match.group(), match.start(), match.end()))

    if not orig_words:
        return []

    for word_str, w_start, w_end in orig_words:
        # Suppress attribution on citation brackets, numbers, and percentage noise
        if is_academic_noise_token(word_str):
            word_attributions.append({
                "word": word_str,
                "attribution": 0.0,
                "importance": 0.0,
            })
            continue

        # Collect saliency of all tokens whose offsets overlap with this word
        word_scores = []
        for i, (tok, (t_start, t_end)) in enumerate(zip(tokens, offset_mapping)):
            if tok in ["[CLS]", "[SEP]", "[PAD]"]:
                continue
            if t_start >= w_start and t_end <= w_end and t_end > t_start:
                word_scores.append(float(token_saliency[i]))
            elif t_start < w_end and t_end > w_start:
                word_scores.append(float(token_saliency[i]))

        if word_scores:
            # Use maximum positive attribution for the word
            score = max(word_scores)
        else:
            score = 0.0

        word_attributions.append({
            "word": word_str,
            "attribution": round(float(score), 4),
            "importance": 0.0,
        })

    # Normalize positive attributions to [0.0, 1.0] for the heatmap
    if word_attributions:
        scores = [w["attribution"] for w in word_attributions]
        max_s = max(scores)
        min_s = min(scores)

        # Scale so highest error-inducing word reaches ~1.0
        if max_s > 0:
            for w in word_attributions:
                if w["attribution"] > 0:
                    w["importance"] = round(float(w["attribution"] / max_s), 3)
                else:
                    w["importance"] = 0.0
        elif max_s > min_s:
            span = max_s - min_s
            for w in word_attributions:
                w["importance"] = round(float((w["attribution"] - min_s) / span), 3)

    return word_attributions


# ==============================================================================
# LINGUISTIC REASONING ENGINE
# ==============================================================================

def diagnose_sentence(
    sentence: str,
    word_attributions: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Produces human-readable diagnostic reasoning for why a sentence was flagged.

    Combines:
    1. Top influential words from model attributions.
    2. Morphological and inflectional irregularity detection.
    3. Academic style, tone, and agreement rules.
    """
    clean_text = sentence.strip()
    if not clean_text:
        return None

    # Identify top influential words from model attribution, excluding citation/number noise
    sorted_words = sorted(
        [w for w in word_attributions if w["importance"] > 0.25 and not is_academic_noise_token(w["word"])],
        key=lambda x: x["importance"],
        reverse=True,
    )
    top_words = [
        w["word"].strip(".,!?;:\"'()[]{}")
        for w in sorted_words[:3]
        if not is_academic_noise_token(w["word"])
    ]

    # 1. Check for Irregular Verb Mistakes
    for word_obj in word_attributions:
        token_clean = word_obj["word"].lower().strip(".,!?;:\"'()[]{}")
        if token_clean in IRREGULAR_VERB_MISTAKES:
            correction, category, explanation = IRREGULAR_VERB_MISTAKES[token_clean]
            return {
                "category": category,
                "problem_word": word_obj["word"],
                "explanation": explanation,
                "suggestions": [correction],
                "top_influential_tokens": [word_obj["word"]],
            }

    # 2. Check for Subject-Verb Agreement Inconsistencies
    for pattern, category, explanation, suggestions in SUBJECT_VERB_PATTERNS:
        match = re.search(pattern, clean_text, re.IGNORECASE)
        if match:
            problem = match.group(0)
            return {
                "category": category,
                "problem_word": problem,
                "explanation": explanation,
                "suggestions": suggestions,
                "top_influential_tokens": top_words or [problem],
            }

    # 3. Check for Academic Style, Informal Register, or Redundancy
    for pattern, category, explanation, suggestions in ACADEMIC_STYLE_PATTERNS:
        match = re.search(pattern, clean_text, re.IGNORECASE)
        if match:
            problem = match.group(0)
            return {
                "category": category,
                "problem_word": problem,
                "explanation": explanation,
                "suggestions": suggestions,
                "top_influential_tokens": [problem] + [w for w in top_words if w.lower() not in problem.lower()],
            }

    # 4. Check for Common Grammatical Confusion Pairs
    confusion_pairs = [
        (r"\btheir\s+(is|are|was|were)\b", "its/their confusion", ["there is", "there are"]),
        (r"\bits\s+a\b", "contraction vs possessive ('it's' vs 'its')", ["it is a", "it's a"]),
        (r"\baffect\b(?=.*(result|outcome|change)\b)", "affect vs effect", ["effect"]),
        (r"\bprinciple\s+(component|investigator)\b", "principle vs principal", ["principal"]),
    ]
    for pattern, category, suggestions in confusion_pairs:
        match = re.search(pattern, clean_text, re.IGNORECASE)
        if match:
            return {
                "category": "Lexical Confusion",
                "problem_word": match.group(0),
                "explanation": f"Possible confusion in usage: {category}.",
                "suggestions": suggestions,
                "top_influential_tokens": top_words or [match.group(0)],
            }

    # 5. Fallback: Synthesize explanation from top model-attributed tokens
    if top_words:
        top_phrase = ", ".join(f"'{w}'" for w in top_words)
        return {
            "category": "Syntactic / Semantic Anomaly",
            "problem_word": top_words[0],
            "explanation": (
                f"The federated model identified {top_phrase} as creating an atypical or ungrammatical "
                "syntactic structure according to academic corpus benchmarks."
            ),
            "suggestions": [f"Review phrasing around {top_phrase}"],
            "top_influential_tokens": top_words,
        }

    return {
        "category": "Linguistic Acceptability",
        "problem_word": None,
        "explanation": "Flagged as deviating from standard linguistic structure in formal academic prose.",
        "suggestions": ["Review sentence structure and clarity."],
        "top_influential_tokens": [],
    }


# ==============================================================================
# ON-DEMAND SHAP EXPLAINER (OPTIONAL DEEP DIVE)
# ==============================================================================

def explain_with_shap(
    sentence: str,
    model: Any,
    tokenizer: Any,
    device: Any,
    max_evals: int = 100,
) -> Dict[str, Any]:
    """
    On-demand SHAP computation for a single sentence.
    Uses shap.Explainer or a lightweight perturbation explainer.
    """
    try:
        import shap  # type: ignore
    except ImportError:
        return {
            "available": False,
            "error": "SHAP package not installed. Install with 'pip install shap'.",
        }

    try:
        def predict_fn(texts: List[str]):
            inputs = tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=64,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = F.softmax(logits, dim=-1).cpu().numpy()
            return probs

        explainer = shap.Explainer(predict_fn, tokenizer)
        shap_values = explainer([sentence], max_evals=max_evals)

        # Extract token-level values for class 0 (error)
        tokens = shap_values.data[0].tolist() if hasattr(shap_values.data[0], "tolist") else list(shap_values.data[0])
        values = shap_values.values[0, :, 0].tolist()

        return {
            "available": True,
            "tokens": tokens,
            "shap_values": [round(float(v), 4) for v in values],
            "base_value": round(float(shap_values.base_values[0, 0]), 4),
        }
    except Exception as exc:
        return {
            "available": False,
            "error": f"SHAP explanation failed: {str(exc)}",
        }
