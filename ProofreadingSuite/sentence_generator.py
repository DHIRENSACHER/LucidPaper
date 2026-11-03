"""
Offline Context-Grounded Academic Sentence Generator.

Generates fluent, grammatically sound replacement sentences for flagged errors.
Grounds generation in whole-paper context:
- Document Title, Abstract & Domain Keywords
- Section Heading & Academic Role (Methods, Results, etc.)
- Surrounding Discourse Sentences (Preceding / Succeeding context)
- Linguistic Diagnostic Category & Model Attributions
- Citation & Equation Anchor Preservation
"""
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from paper_grounding import AnchorShield, DocumentGroundingContext, SentenceContext

try:
    from reasoning import (
        ACADEMIC_STYLE_PATTERNS,
        IRREGULAR_VERB_MISTAKES,
        SUBJECT_VERB_PATTERNS,
    )
except ImportError:
    from .reasoning import (
        ACADEMIC_STYLE_PATTERNS,
        IRREGULAR_VERB_MISTAKES,
        SUBJECT_VERB_PATTERNS,
    )

MODEL_DIR = Path(__file__).resolve().parent / "saved_correction_model"
_generator_state = None


# ==============================================================================
# 1. NEURAL MODEL LOADER (OFFLINE SEQ2SEQ)
# ==============================================================================

def get_generator_model():
    """
    Loads offline Seq2Seq model (Flan-T5 / T5) if saved_correction_model exists.
    Returns (tokenizer, model, device) or (None, None, None).
    """
    global _generator_state
    if _generator_state is not None:
        return _generator_state

    _generator_state = (None, None, None)
    if not MODEL_DIR.exists():
        return _generator_state

    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        return _generator_state

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR)).to(device)
        model.eval()
        _generator_state = (tokenizer, model, device)
    except Exception as e:
        print(f"[WARNING] Could not load offline correction model from {MODEL_DIR}: {e}")
        _generator_state = (None, None, None)

    return _generator_state


# ==============================================================================
# 2. CONTEXT-CONDITIONED PROMPT FORMATTER
# ==============================================================================

def build_context_prompt(
    shielded_sentence: str,
    sentence_ctx: Optional[SentenceContext] = None,
    doc_ctx: Optional[DocumentGroundingContext] = None,
    diagnostic: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Constructs an academic instruction prompt conditioning the correction on
    whole-paper context, section role, and neighbor sentences.
    """
    parts = []

    # 1. Document title & domain keywords
    if doc_ctx:
        if doc_ctx.title:
            parts.append(f"Title: {doc_ctx.title}")
        if doc_ctx.domain_keywords:
            parts.append(f"Field: {', '.join(doc_ctx.domain_keywords[:4])}")

    # 2. Section context
    if sentence_ctx:
        parts.append(f"Section: {sentence_ctx.section_heading} ({sentence_ctx.section_role})")
        if sentence_ctx.prev_sentence:
            # Shorten neighbor to avoid token explosion
            prev_snip = sentence_ctx.prev_sentence.strip()
            if len(prev_snip.split()) > 25:
                prev_snip = " ".join(prev_snip.split()[-25:])
            parts.append(f"Preceding Sentence: {prev_snip}")

    # 3. Diagnostic feedback
    if diagnostic and diagnostic.get("category"):
        cat = diagnostic.get("category")
        prob = diagnostic.get("problem_word")
        if prob:
            parts.append(f"Identified Issue: {cat} involving '{prob}'")
        else:
            parts.append(f"Identified Issue: {cat}")

    context_str = " | ".join(parts) if parts else "Academic Paper"

    prompt = (
        f"Context: {context_str}\n"
        f"Task: Fix grammatical errors and improve academic phrasing in the following manuscript sentence. "
        f"Preserve terminology and citation tags.\n"
        f"Input: {shielded_sentence}\n"
        f"Corrected:"
    )
    return prompt


# ==============================================================================
# 3. RULE-GUIDED DETERMINISTIC SYNTHESIZER (FALLBACK & CI ENGINE)
# ==============================================================================

class RuleGuidedSynthesizer:
    """
    Deterministic context-aware correction engine used when neural weights
    are not yet downloaded or in resource-constrained environments.
    """

    @classmethod
    def synthesize(
        cls,
        sentence: str,
        diagnostic: Optional[Dict[str, Any]] = None,
        sentence_ctx: Optional[SentenceContext] = None,
        doc_ctx: Optional[DocumentGroundingContext] = None,
    ) -> str:
        text = sentence.strip()

        # 1. Apply Irregular Verb correction if diagnosed
        for word, (corr, cat, _) in IRREGULAR_VERB_MISTAKES.items():
            pattern = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
            if pattern.search(text):
                text = pattern.sub(corr, text)

        # 2. Apply Subject-Verb agreement corrections
        for pattern, cat, _, suggestions in SUBJECT_VERB_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match and suggestions:
                matched_str = match.group(0)
                # Find best replacement from suggestion list
                noun_part = match.group(1)
                verb_part = match.group(2) if len(match.groups()) > 1 else ""

                # Special handling for "data/criteria/results is/was"
                if verb_part.lower() == "is":
                    text = re.sub(rf"\b({re.escape(noun_part)})\s+is\b", r"\1 are", text, flags=re.IGNORECASE)
                elif verb_part.lower() == "was":
                    text = re.sub(rf"\b({re.escape(noun_part)})\s+was\b", r"\1 were", text, flags=re.IGNORECASE)
                elif verb_part.lower() == "has been":
                    text = re.sub(rf"\b({re.escape(noun_part)})\s+has been\b", r"\1 have been", text, flags=re.IGNORECASE)
                elif verb_part.lower() == "shows":
                    text = re.sub(rf"\b({re.escape(noun_part)})\s+shows\b", r"\1 show", text, flags=re.IGNORECASE)
                elif verb_part.lower() == "indicates":
                    text = re.sub(rf"\b({re.escape(noun_part)})\s+indicates\b", r"\1 indicate", text, flags=re.IGNORECASE)
                elif verb_part.lower() == "proves":
                    text = re.sub(rf"\b({re.escape(noun_part)})\s+proves\b", r"\1 prove", text, flags=re.IGNORECASE)
                elif verb_part.lower() in ("are", "were", "have"):
                    # Singular indefinite pronouns "each/every one of the X are"
                    sing_map = {"are": "is", "were": "was", "have": "has"}
                    target_v = sing_map.get(verb_part.lower(), "is")
                    text = re.sub(rf"\b({re.escape(noun_part)}\s+of\s+the\s+\w+)\s+{re.escape(verb_part)}\b",
                                  rf"\1 {target_v}", text, flags=re.IGNORECASE)

        # 3. Inverted subject-verb "The model were tested"
        text = re.sub(r"\b(model|system|network|approach|method|framework|pipeline)\s+were\b",
                      r"\1 was", text, flags=re.IGNORECASE)

        # 4. Apply Academic style & redundancy reductions
        for pattern, cat, _, suggestions in ACADEMIC_STYLE_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE) and suggestions:
                rep = suggestions[0] if suggestions[0] != "(omit)" else ""
                text = re.sub(pattern, rep, text, flags=re.IGNORECASE)

        # 5. Fix common confusion pairs
        text = re.sub(r"\btheir\s+(is|are|was|were)\b", r"there \1", text, flags=re.IGNORECASE)
        text = re.sub(r"\bits\s+a\b", r"it is a", text, flags=re.IGNORECASE)
        text = re.sub(r"\bprinciple\s+(component|investigator)\b", r"principal \1", text, flags=re.IGNORECASE)

        # 6. Clean punctuation & whitespace
        text = re.sub(r"\s{2,}", " ", text).strip()
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)

        # Ensure sentence begins with capital and ends with terminal punctuation
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        if text and not text.endswith((".", "!", "?")):
            text = text + "."

        return text


# ==============================================================================
# 4. MAIN GENERATION PIPELINE
# ==============================================================================

def generate_contextual_correction(
    sentence: str,
    sentence_ctx: Optional[SentenceContext] = None,
    doc_ctx: Optional[DocumentGroundingContext] = None,
    diagnostic: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Main entry point for generating a contextual sentence replacement.

    Returns:
    {
        "original_sentence": str,
        "replacement_sentence": str,
        "generator_mode": "neural" | "rule_guided",
        "grounding_summary": {
            "title": str,
            "section": str,
            "section_role": str,
            "domain_keywords": List[str]
        }
    }
    """
    if not sentence or not sentence.strip():
        return {
            "original_sentence": sentence,
            "replacement_sentence": sentence,
            "generator_mode": "noop",
            "grounding_summary": {},
        }

    # Step 1: Shield citations, equations, math
    shielded_text, anchor_map = AnchorShield.shield(sentence)

    tokenizer, model, device = get_generator_model()
    generator_mode = "rule_guided"
    candidate = ""

    # Step 2: Attempt Neural Generation if weights are loaded
    if model is not None and tokenizer is not None:
        try:
            import torch
            prompt = build_context_prompt(shielded_text, sentence_ctx, doc_ctx, diagnostic)
            inputs = tokenizer(
                prompt,
                max_length=256,
                truncation=True,
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    num_beams=4,
                    length_penalty=1.0,
                    repetition_penalty=1.2,
                    early_stopping=True,
                )
            generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
            # If valid non-empty generation and preserves all anchor tags
            if generated_text and len(generated_text.split()) >= 3:
                if all(tag in generated_text for tag in anchor_map):
                    candidate = generated_text
                    generator_mode = "neural"
                else:
                    # Neural dropped citation/math anchor tags, fallback to rule-guided
                    candidate = ""
        except Exception as e:
            print(f"[WARNING] Neural sentence generation failed: {e}. Falling back to rule synthesizer.")
            candidate = ""

    # Step 3: Fallback to Rule-Guided Synthesizer if neural didn't produce candidate
    if not candidate:
        candidate = RuleGuidedSynthesizer.synthesize(
            shielded_text,
            diagnostic=diagnostic,
            sentence_ctx=sentence_ctx,
            doc_ctx=doc_ctx,
        )
        generator_mode = "rule_guided"

    # Step 4: Unshield citations & anchors
    final_replacement = AnchorShield.unshield(candidate, anchor_map)

    # Clean leading/trailing quotes if generated by Seq2Seq
    final_replacement = final_replacement.strip("\"' ")

    grounding_summary = {
        "title": doc_ctx.title if doc_ctx else None,
        "section": sentence_ctx.section_heading if sentence_ctx else "General",
        "section_role": sentence_ctx.section_role if sentence_ctx else "Body",
        "domain_keywords": doc_ctx.domain_keywords[:4] if doc_ctx else [],
        "has_neighbor_context": bool(sentence_ctx and (sentence_ctx.prev_sentence or sentence_ctx.next_sentence)),
    }

    return {
        "original_sentence": sentence,
        "replacement_sentence": final_replacement,
        "generator_mode": generator_mode,
        "grounding_summary": grounding_summary,
    }
