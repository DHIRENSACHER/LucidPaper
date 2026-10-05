"""
Stage 2 - noise removal.

Normalizes line text and drops lines that are not running prose: repeated
headers/footers, page numbers, figure/table captions, and equation/table rows.
Also provides the line-joining logic (with de-hyphenation) used to rebuild
paragraphs.
"""
import re
import unicodedata
from collections import Counter
from typing import Iterable, List

from .extract import Line

# Lines inside the top/bottom margin band are header/footer candidates.
MARGIN_FRACTION = 0.08
# A margin line repeating on at least this share of pages is a running header/footer.
REPEAT_PAGE_FRACTION = 0.4
# Lines whose non-space characters are less than this share letters are
# treated as equations, table rows or other non-prose.
MIN_LETTER_RATIO = 0.5
# Blocks in the lower part of a page set entirely in a font this much smaller
# than body text are footnotes / venue notices.
FOOTNOTE_SIZE_RATIO = 0.93
FOOTNOTE_REGION_START = 0.5
# Blocks inside a figure/table region with fewer words than this are labels or
# cells; longer blocks are kept (e.g. an abstract drawn inside a frame).
FIGURE_TEXT_MAX_WORDS = 30

PAGE_NUMBER_RE = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.IGNORECASE)
CAPTION_RE = re.compile(r"^(fig\.?|figure|table|tab\.|algorithm|listing)\s*[A-Z]?\d+(\.\d+)*\s*[.:|—–-]",
                        re.IGNORECASE)
EQUATION_NUMBER_RE = re.compile(r"\(\s*\d{1,3}[a-z]?\s*\)\s*$")
SENTENCE_END_RE = re.compile(r"[.!?:;][\"'”’)\]]*$")
BULLET_RE = re.compile(r"^[•◦▪‣∙●○■□►–]\s*")


def normalize_text(text: str) -> str:
    """Unicode-normalizes a line (expands ligatures, unifies dashes/spaces) and trims it."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")                     # soft hyphen
    text = re.sub(r"[‐‑]", "-", text)            # unicode hyphens
    text = re.sub(r"\s+", " ", text)
    return BULLET_RE.sub("", text.strip())


def body_font_size(lines: List[Line]) -> float:
    """The font size covering the most characters - the running text size."""
    weights = Counter()
    for line in lines:
        weights[line.size] += len(line.text)
    return weights.most_common(1)[0][0] if weights else 0.0


def _footnote_blocks(lines: List[Line]) -> set:
    """Blocks in the lower page region whose every line is in a small font."""
    body = body_font_size(lines)
    small_blocks, large_blocks = set(), set()
    for line in lines:
        is_small = line.size < body * FOOTNOTE_SIZE_RATIO
        low = line.y0 >= line.page_height * FOOTNOTE_REGION_START
        (small_blocks if is_small and low else large_blocks).add(line.block)
    return small_blocks - large_blocks


def _margin_key(text: str) -> str:
    """Key used to match running headers/footers across pages (digits ignored)."""
    return re.sub(r"\d+", "#", text.lower()).strip()


def _in_margin(line: Line) -> bool:
    band = MARGIN_FRACTION * line.page_height
    return line.y1 <= band or line.y0 >= line.page_height - band


def _is_non_prose(text: str) -> bool:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return True
    letters = sum(c.isalpha() for c in chars)
    if letters / len(chars) < MIN_LETTER_RATIO:
        return True
    # Short line ending in an equation number such as "(3)".
    return bool(EQUATION_NUMBER_RE.search(text)) and len(text.split()) <= 12 and not text.endswith(".")


def remove_noise(lines: List[Line], page_count: int) -> List[Line]:
    """Returns the lines that look like running prose, with normalized text."""
    for line in lines:
        line.text = normalize_text(line.text)
        line.run_in = normalize_text(line.run_in)
    lines = [l for l in lines if l.text]

    repeated = set()
    if page_count >= 2:
        pages_per_key = Counter()
        for key in {(l.page, _margin_key(l.text)) for l in lines if _in_margin(l)}:
            pages_per_key[key[1]] += 1
        threshold = max(2, REPEAT_PAGE_FRACTION * page_count)
        repeated = {k for k, n in pages_per_key.items() if n >= threshold}

    block_words = Counter()
    for line in lines:
        block_words[line.block] += len(line.text.split())
    figure_blocks = {l.block for l in lines if l.in_figure and block_words[l.block] < FIGURE_TEXT_MAX_WORDS}
    caption_blocks = {l.block for l in lines if CAPTION_RE.match(l.text)}
    dropped_blocks = caption_blocks | figure_blocks | _footnote_blocks(lines)

    kept = []
    for line in lines:
        if _in_margin(line) and (_margin_key(line.text) in repeated or PAGE_NUMBER_RE.match(line.text)):
            continue
        if line.block in dropped_blocks:
            continue
        if _is_non_prose(line.text):
            continue
        kept.append(line)
    return kept


def ends_sentence(text: str) -> bool:
    return bool(SENTENCE_END_RE.search(text.rstrip()))


def join_lines(texts: Iterable[str]) -> str:
    """
    Joins wrapped lines into one string.

    A trailing hyphen is removed when the word continues in lowercase on the
    next line ("hyphen-" + "ation" -> "hyphenation"). It is kept, without a
    space, when the word is already a hyphenated compound ("state-of-" +
    "the-art"); before a capitalized/numeric continuation a space is inserted.
    """
    result = ""
    for text in texts:
        text = text.strip()
        if not text:
            continue
        if not result:
            result = text
        elif re.search(r"[A-Za-z]-$", result) and text[0].islower():
            compound = "-" in result.split()[-1][:-1]
            result = (result if compound else result[:-1]) + text
        else:
            result = f"{result} {text}"
    return result
