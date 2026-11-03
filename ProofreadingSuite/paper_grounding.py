"""
Whole-Paper Context & Grounding Engine for Academic Proofreading Suite.

Extracts, structures, and shields manuscript-level context:
1. Document-level context (Title, Abstract, Domain Keyphrases).
2. Structural section context (Section Headings and Discourse Roles).
3. Local neighbor discourse window (Preceding and Succeeding sentences).
4. Academic Anchor Shielding (Guarantees citations, formulas, and references remain uncorrupted).
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    from academic_normalizer import (
        CITATION_BRACKET_PATTERN,
        CITATION_PAREN_PATTERN,
        CROSS_REF_PATTERN,
        EQUATION_REF_PATTERN,
    )
except ImportError:
    from .academic_normalizer import (
        CITATION_BRACKET_PATTERN,
        CITATION_PAREN_PATTERN,
        CROSS_REF_PATTERN,
        EQUATION_REF_PATTERN,
    )


# Academic domain stopwords to exclude from keyphrase extraction
ACADEMIC_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "over", "after", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "this", "that",
    "these", "those", "we", "our", "us", "they", "their", "it", "its", "as", "such",
    "which", "paper", "presents", "proposed", "propose", "study", "approach", "method",
    "author", "authors", "work", "result", "results", "based", "using", "used", "shows",
    "demonstrates", "achieves", "provides", "system", "systems", "furthermore", "however",
    "moreover", "respectively", "experimental", "experiments", "can", "could", "may",
    "might", "will", "would", "shall", "should", "not", "also", "then", "than"
}


# ==============================================================================
# 1. ACADEMIC ANCHOR SHIELD (Preserves Citations, Math & Symbols)
# ==============================================================================

class AnchorShield:
    """
    Shields academic citations, equations, and numeric references with unique
    syntactic placeholder tokens before generative model processing, and restores
    them precisely afterward.
    """

    MATH_PATTERN = re.compile(r"(\$[^$]+\$|\bp\s*[<>=]\s*0?\.\d+\b|\b\d+(?:\.\d+)?\s*%)")

    @classmethod
    def shield(cls, sentence: str) -> Tuple[str, Dict[str, str]]:
        """
        Replaces sensitive academic entities with immutable placeholders.
        Returns: (shielded_sentence, anchor_map)
        """
        anchor_map: Dict[str, str] = {}
        ref_idx = 0
        cite_idx = 0
        eq_idx = 0
        fig_idx = 0
        math_idx = 0

        text = sentence

        # 1. Bracketed citations: [1], [1-3], [2, 4]
        def repl_bracket(match):
            nonlocal ref_idx
            tag = f"__REF_{ref_idx}__"
            anchor_map[tag] = match.group(0)
            ref_idx += 1
            return tag

        text = CITATION_BRACKET_PATTERN.sub(repl_bracket, text)

        # 2. Parenthetical citations: (Smith et al., 2020)
        def repl_paren(match):
            nonlocal cite_idx
            tag = f"__CITE_{cite_idx}__"
            anchor_map[tag] = match.group(0)
            cite_idx += 1
            return tag

        text = CITATION_PAREN_PATTERN.sub(repl_paren, text)

        # 3. Equation cross-references: Eq. (1)
        def repl_eq(match):
            nonlocal eq_idx
            tag = f"__EQ_{eq_idx}__"
            anchor_map[tag] = match.group(0)
            eq_idx += 1
            return tag

        text = EQUATION_REF_PATTERN.sub(repl_eq, text)

        # 4. Figure & table cross-references: Fig. 2, Table 1
        def repl_cross(match):
            nonlocal fig_idx
            tag = f"__FIG_{fig_idx}__"
            anchor_map[tag] = match.group(0)
            fig_idx += 1
            return tag

        text = CROSS_REF_PATTERN.sub(repl_cross, text)

        # 5. Math & statistical markers: $x = y$, p < 0.05, 95%
        def repl_math(match):
            nonlocal math_idx
            tag = f"__MATH_{math_idx}__"
            anchor_map[tag] = match.group(0)
            math_idx += 1
            return tag

        text = cls.MATH_PATTERN.sub(repl_math, text)

        return text, anchor_map

    @classmethod
    def unshield(cls, text: str, anchor_map: Dict[str, str]) -> str:
        """Restores original citations and entities from their placeholder tags."""
        result = text
        for tag, orig in anchor_map.items():
            result = result.replace(tag, orig)
        return result


# ==============================================================================
# 2. DATA STRUCTURES FOR GROUNDING CONTEXT
# ==============================================================================

@dataclass
class SentenceContext:
    """Grounding context surrounding an individual sentence."""
    sentence_idx: int
    section_heading: str
    section_role: str
    prev_sentence: Optional[str] = None
    next_sentence: Optional[str] = None
    page: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentence_idx": self.sentence_idx,
            "section_heading": self.section_heading,
            "section_role": self.section_role,
            "prev_sentence": self.prev_sentence,
            "next_sentence": self.next_sentence,
            "page": self.page,
        }


@dataclass
class DocumentGroundingContext:
    """Whole-paper global grounding context."""
    title: Optional[str] = None
    abstract: Optional[str] = None
    domain_keywords: List[str] = field(default_factory=list)
    sentence_contexts: List[SentenceContext] = field(default_factory=list)

    def get_context_for_index(self, idx: int) -> Optional[SentenceContext]:
        if 0 <= idx < len(self.sentence_contexts):
            return self.sentence_contexts[idx]
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "abstract": self.abstract[:200] + "..." if self.abstract and len(self.abstract) > 200 else self.abstract,
            "domain_keywords": self.domain_keywords,
            "sentence_count": len(self.sentence_contexts),
        }


# ==============================================================================
# 3. CONTEXT EXTRACTION HELPERS
# ==============================================================================

def classify_section_role(heading: str) -> str:
    """Categorizes section heading into its academic functional role."""
    h = heading.lower()
    if any(k in h for k in ["abstract"]):
        return "Abstract"
    if any(k in h for k in ["intro", "background", "preliminar"]):
        return "Introduction"
    if any(k in h for k in ["method", "approach", "model", "architecture", "system", "framework", "design"]):
        return "Methodology"
    if any(k in h for k in ["experiment", "result", "evaluation", "benchmark", "analysis", "discussion"]):
        return "Evaluation / Results"
    if any(k in h for k in ["conclus", "future work", "summary"]):
        return "Conclusion"
    return "Body"


def extract_domain_keyphrases(text: str, top_k: int = 8) -> List[str]:
    """
    Extracts high-value domain keyphrases from text using n-gram frequency,
    ignoring common academic stopwords and punctuation.
    """
    if not text or not text.strip():
        return []

    tokens = [
        t.lower().strip(".,!?;:\"'()[]{}")
        for t in re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", text)
    ]
    meaningful = [t for t in tokens if t not in ACADEMIC_STOPWORDS and len(t) > 2]

    candidates: List[str] = []

    # 1. Unigrams
    candidates.extend(meaningful)

    # 2. Bigrams
    for i in range(len(meaningful) - 1):
        w1, w2 = meaningful[i], meaningful[i + 1]
        candidates.append(f"{w1} {w2}")

    # 3. Capitalized technical phrases from original text (e.g. Federated Learning, DistilBERT)
    for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text):
        phrase = match.group(1).lower()
        if not any(w in ACADEMIC_STOPWORDS for w in phrase.split()):
            candidates.append(phrase)

    counts = Counter(candidates)
    # Deduplicate substrings
    sorted_items = sorted(counts.items(), key=lambda x: (x[1], len(x[0].split())), reverse=True)
    selected: List[str] = []
    for phrase, count in sorted_items:
        if any(phrase in s or s in phrase for s in selected):
            continue
        selected.append(phrase)
        if len(selected) >= top_k:
            break

    return selected


def build_text_grounding(sentences: List[str], title: Optional[str] = None) -> DocumentGroundingContext:
    """
    Builds a DocumentGroundingContext from a flat list of sentences (e.g. from plain text input).
    """
    full_text = " ".join(sentences)
    keywords = extract_domain_keyphrases(full_text, top_k=6)

    # Attempt to derive title or abstract if not provided
    derived_title = title
    abstract = None

    if sentences:
        if not derived_title and len(sentences[0].split()) <= 15 and not sentences[0].endswith((".", "!", "?")):
            derived_title = sentences[0]

        # Use first 1-2 sentences as abstract/introductory context if long enough
        abstract = " ".join(sentences[:min(2, len(sentences))])

    sentence_contexts: List[SentenceContext] = []
    total = len(sentences)

    for i, s in enumerate(sentences):
        prev_s = sentences[i - 1] if i > 0 else None
        next_s = sentences[i + 1] if i < total - 1 else None
        sentence_contexts.append(SentenceContext(
            sentence_idx=i,
            section_heading="General Manuscript",
            section_role="Body",
            prev_sentence=prev_s,
            next_sentence=next_s,
            page=1,
        ))

    return DocumentGroundingContext(
        title=derived_title,
        abstract=abstract,
        domain_keywords=keywords,
        sentence_contexts=sentence_contexts,
    )


def build_document_grounding_from_sections(
    sections: List[Dict[str, Any]],
    title: Optional[str] = None,
) -> Tuple[DocumentGroundingContext, List[str]]:
    """
    Builds a DocumentGroundingContext from structured sections (from PDF ingestion),
    flattening sentences while maintaining section and neighbor context.
    Returns: (DocumentGroundingContext, flat_sentences_list)
    """
    flat_sentences: List[str] = []
    sentence_contexts: List[SentenceContext] = []

    abstract_text = None
    all_texts: List[str] = []

    global_idx = 0
    for sec in sections:
        heading = sec.get("heading", "Section")
        role = classify_section_role(heading)
        page = sec.get("page", 1)
        sec_sentences = [
            s.text if hasattr(s, "text") else (s if isinstance(s, str) else s.get("text", ""))
            for s in sec.get("sentences", [])
        ]

        if role == "Abstract" and sec_sentences:
            abstract_text = " ".join(sec_sentences)

        all_texts.extend(sec_sentences)
        num_in_sec = len(sec_sentences)

        for i, s_text in enumerate(sec_sentences):
            prev_s = sec_sentences[i - 1] if i > 0 else None
            next_s = sec_sentences[i + 1] if i < num_in_sec - 1 else None

            sentence_contexts.append(SentenceContext(
                sentence_idx=global_idx,
                section_heading=heading,
                section_role=role,
                prev_sentence=prev_s,
                next_sentence=next_s,
                page=page,
            ))
            flat_sentences.append(s_text)
            global_idx += 1

    full_text = " ".join(all_texts)
    domain_keywords = extract_domain_keyphrases(full_text, top_k=8)

    grounding = DocumentGroundingContext(
        title=title,
        abstract=abstract_text,
        domain_keywords=domain_keywords,
        sentence_contexts=sentence_contexts,
    )
    return grounding, flat_sentences
