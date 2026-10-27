"""
Academic text normalizer and citation sanitizer for the Federated Proofreading Suite.

Ensures that general English grammar models (e.g. DistilBERT trained on CoLA)
do not falsely flag academic constructs such as:
1. Bracketed reference citations: [2], [11], [1-3], [1], [4], [1]–[4]
2. Author-year parenthetical citations: (Smith et al., 2020), (Jones, 2019; Doe, 2021)
3. Technical metric and statistical clauses: EER below 1.5%, p < 0.05, 95% CI
4. Alphanumeric model and dataset codes: ResNet-34, VGG-16, GPT-4
"""
import re
from typing import Any, Dict, List

# Bracketed reference citations:
# Matches [2], [11], [2], [11], [1-3], [1–4], [1, 3, 5], [1], [2]
CITATION_BRACKET_PATTERN = re.compile(
    r"\[\s*\d+(?:[\s,–-]+[a-zA-Z\d]+)*\s*\](?:\s*,\s*\[\s*\d+(?:[\s,–-]+[a-zA-Z\d]+)*\s*\])*"
)

# Parenthetical citations:
# Matches (Smith et al., 2020), (Jones, 2019; Doe & Smith, 2021)
CITATION_PAREN_PATTERN = re.compile(
    r"\([A-Z][A-Za-z\s&–-]+(?:\s+et\s+al\.)?,\s*\d{4}(?:;\s*[A-Z][A-Za-z\s&–-]+(?:\s+et\s+al\.)?,\s*\d{4})*\)"
)

# Equation cross-references: Eq. (1), Equation (3.2)
EQUATION_REF_PATTERN = re.compile(
    r"\b(?:Eq\.|Equation|Eqs\.|Equations)\s*\(\s*[\d.]+\s*\)",
    re.IGNORECASE,
)

# Section / Figure / Table cross-references with numbers: Fig. 2, Table 3, Section 4.1
CROSS_REF_PATTERN = re.compile(
    r"\b(?:Fig\.|Figure|Table|Section|Sec\.)\s+\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)


def sanitize_academic_sentence(sentence: str) -> str:
    """
    Sanitizes academic citations, numeric statistics, and model codes
    to produce a clean linguistic representation for grammar classification,
    while preserving the core grammatical structure and original meaning.
    """
    if not sentence or not sentence.strip():
        return ""

    s = sentence.strip()

    # 1. Remove bracketed numeric citations: e.g. [2], [11] or [1-3]
    s = CITATION_BRACKET_PATTERN.sub("", s)

    # 2. Remove parenthetical citations: e.g. (Smith et al., 2020)
    s = CITATION_PAREN_PATTERN.sub("", s)

    # 3. Remove equation cross references: e.g. Eq. (1)
    s = EQUATION_REF_PATTERN.sub("the equation", s)

    # 4. Normalize technical metric abbreviations + percentage clauses:
    # e.g. "at EER below 1.5%" -> "with high accuracy"
    s = re.sub(
        r"\b(?:at|with|achieving)\s+(?:an?\s+)?(?:EER|FAR|FRR|WER|CER|error\s+rate)\s*(?:of|below|above|<=|>=|<|>)?\s*\d+(?:\.\d+)?\s*%",
        "with high accuracy",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(?:with|at|achieving)\s+(?:an?\s+)?(?:accuracy|precision|recall|F1|F1-score|score|AUC)\s*(?:of|below|above|<=|>=|<|>)?\s*\d+(?:\.\d+)?\s*%",
        "with high accuracy",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(?:EER|FAR|FRR|WER|CER)\s*(?:below|above|of|<=|>=|<|>)\s*\d+(?:\.\d+)?\s*%",
        "high accuracy",
        s,
        flags=re.IGNORECASE,
    )

    # 5. Normalize standalone percentages: "1.5%" -> "several percent", "95%" -> "many percent"
    s = re.sub(r"\b\d+(?:\.\d+)?\s*%", "several percent", s)

    # 6. Normalize statistical significance markers: "p < 0.05", "p > 0.01"
    s = re.sub(r"\bp\s*[<>=]\s*0?\.\d+\b", "statistically significant", s, flags=re.IGNORECASE)

    # 7. Normalize hyphenated model/hardware codes: e.g. "ResNet-34" -> "ResNet", "VGG-16" -> "VGG"
    s = re.sub(r"\b([A-Za-z]+)-\d+\b", r"\1", s)
    s = re.sub(r"\b([A-Za-z]{3,})\s+and\s+\1\b", r"\1", s)

    # 8. Clean up punctuation artifacts caused by removal:
    # Remove orphan commas before periods or semicolons: e.g. ", ." -> "."
    s = re.sub(r",\s*([.,;:!?])", r"\1", s)
    # Remove consecutive commas: ", ," -> ","
    s = re.sub(r",\s*,+", ",", s)
    # Remove whitespace before sentence-ending punctuation: "word ." -> "word."
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    # Collapse multiple spaces
    s = re.sub(r"\s{2,}", " ", s).strip()

    return s


def is_academic_noise_token(token: str) -> bool:
    """
    Identifies tokens that represent numeric data, citations, or statistical metrics
    rather than natural linguistic or grammatical vocabulary.
    """
    if not token:
        return True

    t_strip = token.strip()
    if re.match(r"^\[?\d+(?:[–,-]\d+)*\]?[.,;:]*$", t_strip):
        return True

    clean = token.strip(".,!?;:\"'()[]{}–-/*\\")
    if not clean:
        return True

    # Pure integer or decimal number (e.g., "2", "11", "1.5")
    if clean.isdigit():
        return True

    # Numeric percentage (e.g., "1.5%", "95%")
    if re.fullmatch(r"\d+(?:\.\d+)?%?", clean):
        return True

    # Bracketed citation formats (e.g., "[2]", "[11]")
    if re.fullmatch(r"\[\d+(?:[–,-]\d+)*\]", t_strip):
        return True

    # Mathematical operators and statistical abbreviations
    if clean.lower() in [
        "<", ">", "=", "±", "+", "-", "%", "ci", "eer", "far", "frr", "wer", "cer", "f1", "auc"
    ]:
        return True

    if re.match(r"^[pP][<>=]", clean):
        return True

    return False


def filter_academic_attributions(
    word_attributions: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Zeroes out attribution on tokens that are citations, numbers, or statistical metrics,
    re-normalizing genuine grammatical words so that false numeric features never dominate.
    """
    filtered = []
    for item in word_attributions:
        word = item["word"]
        attr = item["attribution"]
        if is_academic_noise_token(word):
            # Suppress attribution on citation numbers and metrics
            filtered.append({
                "word": word,
                "attribution": 0.0,
                "importance": 0.0,
            })
        else:
            filtered.append(dict(item))

    # Re-normalize remaining positive attributions
    positive_scores = [w["attribution"] for w in filtered if w["attribution"] > 0]
    if positive_scores:
        max_s = max(positive_scores)
        for w in filtered:
            if w["attribution"] > 0:
                w["importance"] = round(float(w["attribution"] / max_s), 3)
            else:
                w["importance"] = 0.0

    return filtered
