"""
Sentence splitting tuned for academic prose.

A plain "split after . ! ?" breaks on abbreviations that are everywhere in
papers ("et al.", "e.g.", "Fig. 3", "J. Smith"). This splitter only breaks at
a terminator followed by whitespace and an uppercase letter, digit, quote or
bracket, and never after a known abbreviation or a single initial.
"""
import re
from typing import List

# Always abbreviations, whatever follows (compared lowercase with dots removed).
# "etc." is deliberately absent: before a capitalized word it usually ends a sentence.
ABBREVIATIONS = {
    "al", "eg", "ie", "cf", "vs", "viz", "resp", "approx", "ca",
    "dr", "mr", "mrs", "ms", "prof", "jr", "sr", "inc", "ltd", "corp",
    "univ", "dept", "est", "ibid",
}
# Abbreviations only when followed by a number or bracket ("Fig. 3", "Eq. (2)").
NUMBERED_ABBREVIATIONS = {
    "fig", "figs", "eq", "eqs", "sec", "secs", "ref", "refs", "tab", "no",
    "nos", "vol", "pp", "p", "ch", "chap", "thm", "lem", "def", "prop", "alg",
    "app", "art",
}

BOUNDARY_RE = re.compile(r"[.!?][\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])")


def _word_before(text: str, end: int) -> str:
    """Returns the token ending just before position `end` (the terminator)."""
    start = end
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return text[start:end].lstrip("([\"'“‘")


def _is_abbreviation(text: str, terminator: int, next_start: int) -> bool:
    if text[terminator] != ".":
        return False
    word = _word_before(text, terminator)
    key = word.replace(".", "").lower()
    if not key:
        return False
    if len(word) == 1 and word.isupper():
        return True  # initial, e.g. "J. Smith"
    if key in ABBREVIATIONS:
        return True
    if key in NUMBERED_ABBREVIATIONS:
        return next_start < len(text) and (text[next_start].isdigit() or text[next_start] in "([")
    return False


def split_sentences(text: str) -> List[str]:
    """Splits a paragraph into sentences, preserving the original wording."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences, start = [], 0
    for match in BOUNDARY_RE.finditer(text):
        if _is_abbreviation(text, match.start(), match.end()):
            continue
        sentence = text[start:match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences
