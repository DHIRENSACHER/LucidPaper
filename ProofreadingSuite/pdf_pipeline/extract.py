"""
Stage 1 - raw extraction.

Opens a PDF with PyMuPDF and turns every horizontal text line into a `Line`
record carrying the layout hints later stages need: font size, boldness,
position on the page and the block it belongs to. Blocks are put into reading
order so two-column papers are read column by column.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import pymupdf

from .errors import EncryptedPDFError, InvalidPDFError, PDFTooLargeError, ScannedPDFError

PDFSource = Union[str, Path, bytes]

# A page with fewer extractable characters than this, but with images, is
# treated as a scanned page.
SCANNED_PAGE_CHAR_THRESHOLD = 20
# A block crossing the vertical midline by more than this many points spans
# both columns (title, abstract, single-column body).
MIDLINE_TOLERANCE = 10
BOLD_FLAG = 1 << 4
# Longest bold run-in heading recognized at the start of a line ("Residual Dropout We apply...").
MAX_RUN_IN_WORDS = 8
# Images / vector-graphic clusters smaller than this share of the page are ignored.
FIGURE_MIN_PAGE_FRACTION = 0.01

# Ligatures are expanded (no TEXT_PRESERVE_LIGATURES) and text outside the
# page's media box is ignored.
TEXT_FLAGS = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP


@dataclass
class Line:
    page: int            # 1-based page number
    block: int           # block index in reading order (unique per document)
    text: str
    size: float          # dominant font size in points
    bold: bool
    x0: float
    y0: float
    x1: float
    y1: float
    page_width: float
    page_height: float
    run_in: str = ""     # bold prefix of an otherwise regular line, e.g. a paragraph heading
    in_figure: bool = False  # block lies inside an image or vector-graphics region


def open_pdf(source: PDFSource, max_bytes: int, max_pages: int) -> pymupdf.Document:
    """Opens a PDF from a path or raw bytes, enforcing size and page limits."""
    try:
        if isinstance(source, (bytes, bytearray)):
            if len(source) > max_bytes:
                raise PDFTooLargeError(f"PDF is larger than {max_bytes // (1024 * 1024)} MB.")
            doc = pymupdf.open(stream=bytes(source), filetype="pdf")
        else:
            path = Path(source)
            if not path.is_file():
                raise InvalidPDFError(f"File not found: {path}")
            if path.stat().st_size > max_bytes:
                raise PDFTooLargeError(f"PDF is larger than {max_bytes // (1024 * 1024)} MB.")
            doc = pymupdf.open(path, filetype="pdf")
    except (PDFTooLargeError, InvalidPDFError):
        raise
    except Exception as exc:  # PyMuPDF raises several types for corrupt input
        raise InvalidPDFError("The file could not be read as a PDF.") from exc

    if doc.needs_pass:
        doc.close()
        raise EncryptedPDFError("The PDF is password-protected. Please upload an unlocked copy.")
    if doc.page_count == 0:
        doc.close()
        raise InvalidPDFError("The PDF has no pages.")
    if doc.page_count > max_pages:
        count = doc.page_count
        doc.close()
        raise PDFTooLargeError(f"PDF has {count} pages; the limit is {max_pages}.")
    return doc


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & BOLD_FLAG) or "bold" in span["font"].lower()


def _line_from_spans(spans: List[dict]) -> Tuple[str, float, bool, str]:
    """
    Joins spans into one line and picks the size/boldness covering most
    characters. Also returns a leading bold run-in heading, if any.
    """
    text = "".join(span["text"] for span in spans)
    size_weight, bold_chars, total_chars = {}, 0, 0
    for span in spans:
        n = len(span["text"].strip())
        if n == 0:
            continue
        size = round(span["size"], 1)
        size_weight[size] = size_weight.get(size, 0) + n
        bold_chars += n if _is_bold(span) else 0
        total_chars += n
    size = max(size_weight, key=size_weight.get) if size_weight else 0.0
    bold = total_chars > 0 and bold_chars / total_chars > 0.5

    run_in = ""
    if not bold:
        lead = 0
        while lead < len(spans) and (_is_bold(spans[lead]) or not spans[lead]["text"].strip()):
            lead += 1
        prefix = "".join(s["text"] for s in spans[:lead]).strip()
        if prefix and lead < len(spans) and len(prefix.split()) <= MAX_RUN_IN_WORDS:
            run_in = prefix
    return text, size, bold, run_in


def _reading_order(blocks: List[dict], page_width: float) -> List[dict]:
    """
    Orders text blocks for one page.

    Blocks crossing the vertical midline (titles, abstracts, single-column
    body) act as separators; the column blocks between two separators are
    read left column first, then right.
    """
    ordered, pending = [], []
    mid = page_width / 2

    def flush():
        pending.sort(key=lambda b: (0 if b["bbox"][2] <= mid + MIDLINE_TOLERANCE else 1, b["bbox"][1]))
        ordered.extend(pending)
        pending.clear()

    for block in sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        x0, x1 = block["bbox"][0], block["bbox"][2]
        spans_midline = x0 < mid - MIDLINE_TOLERANCE and x1 > mid + MIDLINE_TOLERANCE
        if spans_midline:
            flush()
            ordered.append(block)
        else:
            pending.append(block)
    flush()
    return ordered


def _figure_regions(page: pymupdf.Page) -> List[pymupdf.Rect]:
    """Bounding boxes of images and of clustered vector graphics (charts, diagrams, table grids)."""
    min_area = FIGURE_MIN_PAGE_FRACTION * page.rect.width * page.rect.height
    regions = []
    try:
        regions += [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
        regions += page.cluster_drawings()
    except Exception:  # malformed graphics should never block text extraction
        return []
    return [r for r in regions if r.width * r.height >= min_area]


def _in_regions(bbox, regions: List[pymupdf.Rect]) -> bool:
    center = pymupdf.Point((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    return any(center in region for region in regions)


def extract_lines(doc: pymupdf.Document) -> Tuple[List[Line], List[str]]:
    """
    Returns all horizontal text lines in reading order plus extraction warnings.

    Raises ScannedPDFError when no page has a usable text layer.
    """
    lines: List[Line] = []
    warnings: List[str] = []
    scanned_pages: List[int] = []
    block_counter = 0

    for page_index in range(doc.page_count):
        page = doc[page_index]
        width, height = page.rect.width, page.rect.height
        data = page.get_text("dict", flags=TEXT_FLAGS)
        text_blocks = [b for b in data["blocks"] if b.get("type") == 0]

        page_chars = sum(
            len(span["text"].strip())
            for b in text_blocks for line in b["lines"] for span in line["spans"]
        )
        if page_chars < SCANNED_PAGE_CHAR_THRESHOLD and page.get_images(full=False):
            scanned_pages.append(page_index + 1)
            continue

        regions = _figure_regions(page)
        for block in _reading_order(text_blocks, width):
            in_figure = _in_regions(block["bbox"], regions)
            emitted = False
            for raw_line in block["lines"]:
                cos, sin = raw_line["dir"]
                if abs(sin) > 0.1 or cos <= 0:
                    continue  # rotated text, e.g. arXiv side stamps
                text, size, bold, run_in = _line_from_spans(raw_line["spans"])
                if not text.strip():
                    continue
                x0, y0, x1, y1 = raw_line["bbox"]
                lines.append(Line(page_index + 1, block_counter, text, size, bold,
                                  x0, y0, x1, y1, width, height, run_in, in_figure))
                emitted = True
            if emitted:
                block_counter += 1

    if not lines:
        if scanned_pages:
            raise ScannedPDFError(
                "This PDF appears to be scanned (no selectable text). "
                "Only digital PDFs exported from Word/LaTeX are supported."
            )
        raise ScannedPDFError("No extractable text was found in this PDF.")
    if scanned_pages:
        warnings.append(
            f"Skipped {len(scanned_pages)} page(s) without a text layer "
            f"(possibly scanned): {', '.join(map(str, scanned_pages))}."
        )
    return lines, warnings
