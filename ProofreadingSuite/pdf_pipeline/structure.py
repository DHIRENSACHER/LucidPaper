"""
Stage 3 - document structure.

Detects the title and section headings (level 1 = section, level 2 =
subsection / run-in paragraph heading) from cleaned lines, drops front matter
(authors, affiliations) and everything from the References section onward,
and rebuilds paragraphs inside each section.
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .clean import body_font_size, ends_sentence, join_lines
from .extract import Line

KNOWN_SECTIONS = [
    "abstract", "introduction", "background", "related work", "related works",
    "literature review", "preliminaries", "problem statement", "problem formulation",
    "method", "methods", "methodology", "materials and methods", "proposed method",
    "proposed approach", "approach", "model", "system design", "system architecture",
    "implementation", "experiments", "experimental setup", "experimental results",
    "evaluation", "results", "results and discussion", "discussion", "analysis",
    "case study", "conclusion", "conclusions", "conclusion and future work",
    "conclusions and future work", "future work", "limitations", "summary",
    "acknowledgment", "acknowledgments", "acknowledgement", "acknowledgements",
    "keywords", "index terms", "appendix",
]
REFERENCE_SECTIONS = {"references", "bibliography", "works cited", "literature cited", "reference"}
# Headings recognized even when set in plain body font.
PLAIN_FONT_HEADINGS = {"abstract"} | REFERENCE_SECTIONS
# Sections kept in the output for context but not sent to the proofreader.
NON_PROOFREAD_SECTIONS = {"keywords", "index terms"}

NUMBERING_RE = re.compile(r"^((\d+(\.\d+)*)\.?|[IVXLC]+\.|[A-H]\.)\s+")
SUBSECTION_NUMBER_RE = re.compile(r"^\d+\.\d+")
# "Abstract— text", "Abstract. text", "Keywords: a, b" written on one line.
INLINE_HEADING_RE = re.compile(
    r"^(abstract|keywords|key words|index terms)\s*[—–:.\-]\s*(.+)$", re.IGNORECASE
)
MAX_HEADING_WORDS = 12
MAX_HEADING_CHARS = 90
# Headings and titles must be at least this much larger than body text when
# they are recognized by font size.
HEADING_SIZE_RATIO = 1.15
TITLE_SIZE_RATIO = 1.2
# Paragraphs shorter than this with no sentence punctuation are table cells,
# axis labels or other figure text.
MIN_FRAGMENT_WORDS = 15


@dataclass
class Paragraph:
    page: int
    text: str


@dataclass
class Section:
    heading: str
    page: int
    level: int = 1
    proofread: bool = True
    paragraphs: List[Paragraph] = field(default_factory=list)


def _canonical(text: str) -> str:
    stripped = NUMBERING_RE.sub("", text).strip().rstrip(":.").strip()
    return re.sub(r"\s+", " ", stripped).lower()


def _heading(line: Line, body_size: float, lines_in_block: int) -> Optional[Tuple[str, int]]:
    """Returns (label, level) if `line` is a section heading, else None."""
    text = line.text.strip()
    if len(text) > MAX_HEADING_CHARS or len(text.split()) > MAX_HEADING_WORDS:
        return None
    canonical = _canonical(text)
    if not canonical or not canonical[0].isalpha():
        return None
    larger = line.size >= body_size * HEADING_SIZE_RATIO
    stands_out = line.bold or larger or text.isupper()
    label = NUMBERING_RE.sub("", text).strip().rstrip(":.").strip()
    numbered = NUMBERING_RE.match(text)

    if canonical in KNOWN_SECTIONS or canonical in REFERENCE_SECTIONS:
        # Table header cells like "Model" are plain body text; real headings
        # stand out, apart from a few names often set in body font.
        plain_heading = canonical in PLAIN_FONT_HEADINGS and text[0].isupper() and not text.endswith(".")
        return (label, 1) if (stands_out or plain_heading) else None
    if not label[:1].isupper() or (text.endswith((".", ",", ";")) and not numbered):
        return None
    if numbered and stands_out:
        return label, 2 if SUBSECTION_NUMBER_RE.match(text) else 1
    if line.bold and larger:
        return label, 1
    if line.bold and lines_in_block == 1:
        return label, 2
    return None


def _run_in_label(prefix: str, rest: str) -> Optional[str]:
    """
    Validates a bold run-in paragraph heading. Emphasized subjects ("BERT is
    ...") are not headings: the remainder must start uppercase or the bold
    prefix must end with "." or ":".
    """
    if not prefix or not rest or len(prefix.split()) > MAX_HEADING_WORDS:
        return None
    if not (rest[0].isupper() or prefix.endswith((".", ":"))):
        return None
    label = NUMBERING_RE.sub("", prefix).strip().rstrip(".:").strip()
    return label if label[:1].isupper() else None


def _run_in_heading(line: Line) -> Optional[Tuple[str, str]]:
    """'Residual Dropout We apply...' (bold prefix in one line) -> ('Residual Dropout', 'We apply...')."""
    if not line.run_in or not line.text.startswith(line.run_in):
        return None
    rest = line.text[len(line.run_in):].strip()
    label = _run_in_label(line.run_in, rest)
    return (label, rest) if label else None


def _is_side_run_in(line: Line, next_line: Optional[Line]) -> bool:
    """A bold line followed, on the same baseline, by regular text in the same block."""
    return (line.bold and next_line is not None and next_line.block == line.block
            and not next_line.bold and abs(next_line.y0 - line.y0) < 2
            and _run_in_label(line.text, next_line.text) is not None)


def _run_in_level(label: str) -> int:
    """Run-in headings are paragraph headings, unless they name a known section."""
    return 1 if _canonical(label) in KNOWN_SECTIONS else 2


def _display_label(label: str) -> str:
    """Title-cases shouted headings ("INTRODUCTION") but keeps acronyms ("BERT", "GLUE")."""
    return label.title() if label.isupper() and len(label) > 5 else label


def _detect_title(lines: List[Line], body_size: float) -> Tuple[Optional[str], set]:
    """Finds the title: the largest text on page 1, upper half, clearly above body size."""
    candidates = [l for l in lines if l.page == 1 and l.y0 < l.page_height / 2]
    if not candidates:
        return None, set()
    top_size = max(l.size for l in candidates)
    if top_size < body_size * TITLE_SIZE_RATIO:
        return None, set()
    title_lines = [l for l in candidates if abs(l.size - top_size) < 0.5]
    # Keep only the first contiguous run (a multi-line title).
    first_block = title_lines[0].block
    title_lines = [l for l in title_lines if l.block - first_block <= 1]
    return join_lines(l.text for l in title_lines), {id(l) for l in title_lines}


def _append_text(section: Section, page: int, text: str, new_block: bool) -> None:
    """
    Adds text to the section, starting a new paragraph on a new PDF block unless
    the previous paragraph was cut mid-sentence (column or page break).
    """
    if section.paragraphs:
        last = section.paragraphs[-1]
        continues = not ends_sentence(last.text) and text[:1].islower()
        if not new_block or continues:
            last.text = join_lines([last.text, text])
            return
    section.paragraphs.append(Paragraph(page=page, text=text))


def _is_fragment(paragraph: Paragraph) -> bool:
    return len(paragraph.text.split()) < MIN_FRAGMENT_WORDS and not re.search(r"[.!?]", paragraph.text)


def build_structure(lines: List[Line]) -> Tuple[Optional[str], List[Section], dict]:
    """
    Groups cleaned lines into titled sections.

    Returns (title, sections, info) where info records what was dropped.
    """
    body_size = body_font_size(lines)
    title, title_ids = _detect_title(lines, body_size)
    lines = [l for l in lines if id(l) not in title_ids]

    block_sizes = Counter(l.block for l in lines)
    headings = [_heading(l, body_size, block_sizes[l.block]) for l in lines]
    inlines = [None if h else INLINE_HEADING_RE.match(l.text) for l, h in zip(lines, headings)]
    for i, line in enumerate(lines):
        next_line = lines[i + 1] if i + 1 < len(lines) else None
        if _is_side_run_in(line, next_line):
            label = _run_in_label(line.text, next_line.text)
            headings[i] = (label, _run_in_level(label))
    first_heading = next((i for i, (h, m) in enumerate(zip(headings, inlines))
                          if (h and h[1] == 1) or m), None)
    info = {"front_matter_removed": False, "references_removed": False}

    # Text before the first top-level heading on the opening pages is
    # authors/affiliations (bold author names look like subheadings).
    start = 0
    if first_heading is not None and lines[first_heading].page <= 2 and first_heading > 0:
        start = first_heading
        info["front_matter_removed"] = True

    sections: List[Section] = []
    current: Optional[Section] = None
    prev_block = None

    def open_section(label: str, level: int, page: int) -> Section:
        canonical = _canonical(label)
        section = Section(heading=_display_label(label), page=page,
                          level=level, proofread=canonical not in NON_PROOFREAD_SECTIONS)
        sections.append(section)
        return section

    for line, heading, inline in zip(lines[start:], headings[start:], inlines[start:]):
        new_block = line.block != prev_block
        run_in = _run_in_heading(line) if new_block and not (heading or inline) else None
        text = line.text

        if heading or inline:
            label, level = heading or (inline.group(1), 1)
            if _canonical(label) in REFERENCE_SECTIONS:
                info["references_removed"] = True
                break
            current = open_section(label, level, line.page)
            prev_block = None
            if heading:
                continue
            text, new_block = inline.group(2), True
        elif run_in:
            current = open_section(run_in[0], _run_in_level(run_in[0]), line.page)
            text = run_in[1]

        if current is None:
            current = open_section("Body", 1, line.page)
        _append_text(current, line.page, text, new_block=new_block)
        prev_block = line.block

    for section in sections:
        if section.proofread:  # keyword lists legitimately lack sentence punctuation
            section.paragraphs = [p for p in section.paragraphs if not _is_fragment(p)]
    sections = [s for s in sections if s.paragraphs]
    return title, sections, info
