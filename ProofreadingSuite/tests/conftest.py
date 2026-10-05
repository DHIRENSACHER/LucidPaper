"""Shared fixtures: synthetic PDFs built with PyMuPDF so no binary fixtures are committed."""
import sys
from pathlib import Path

import pymupdf
import pytest

SUITE_DIR = Path(__file__).resolve().parent.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

BODY = 10
HEADER_TEXT = "Journal of Test Studies, Vol. 1"


def _write(page, y, text, size=BODY, bold=False, x=72):
    page.insert_text((x, y), text, fontsize=size, fontname="hebo" if bold else "helv")


def _running_header_footer(page, number):
    _write(page, 30, HEADER_TEXT, size=8)
    _write(page, 770, str(number), size=8, x=300)


def build_paper() -> bytes:
    """A two-page single-column paper exercising every cleaning/structure rule."""
    doc = pymupdf.open()

    page = doc.new_page()
    _running_header_footer(page, 1)
    _write(page, 100, "A Study of Federated Proofreading", size=18, bold=True)
    _write(page, 130, "Jane Doe, University of Somewhere")
    _write(page, 180, "Abstract", size=12, bold=True)
    _write(page, 200, "Academic writing quality matters. Prior work by Smith et al. shows")
    _write(page, 213, "improvements, e.g. in clarity. This paper studies hyphen-")
    _write(page, 226, "ation in extracted text.")
    _write(page, 280, "1 Introduction", size=12, bold=True)
    _write(page, 300, "Federated learning keeps data local. As shown in Fig. 2 the model")
    _write(page, 313, "converges quickly.")
    _write(page, 380, "Figure 1: Overview of the system architecture.", size=9)
    _write(page, 440, "E = mc^2 + 3 = 4 * 7 (1)")

    page = doc.new_page()
    _running_header_footer(page, 2)
    _write(page, 100, "2 Methods", size=12, bold=True)
    _write(page, 120, "We train the model on three clients. Results are promising.")
    _write(page, 200, "References", size=12, bold=True)
    _write(page, 220, "[1] J. Smith. A paper about grammar. 2020.")

    data = doc.tobytes()
    doc.close()
    return data


def build_layout_paper() -> bytes:
    """Subsections, run-in headings, a figure with labels, and a footnote."""
    doc = pymupdf.open()
    page = doc.new_page()
    _write(page, 80, "Layout Rules in Practice", size=18, bold=True)
    _write(page, 120, "1 Introduction", size=12, bold=True)
    _write(page, 140, "This paper checks layout handling. It has several parts.")
    _write(page, 170, "1.1 Background Details", bold=True)
    _write(page, 190, "Subsections are detected from numbering and bold text.")
    _write(page, 220, "Residual Dropout", bold=True)
    _write(page, 220, "We apply dropout to every layer.", x=170)
    _write(page, 250, "Results.", bold=True)
    _write(page, 250, "The emphasized lead word starts this paragraph.", x=120)
    _write(page, 280, "2 GLUE", size=12, bold=True)
    _write(page, 300, "The benchmark contains nine tasks.")
    page.draw_rect(pymupdf.Rect(72, 400, 300, 500), color=(0, 0, 0))
    _write(page, 450, "Encoder", x=100)
    _write(page, 470, "Decoder", x=200)
    _write(page, 700, "1 Code is available online at the project website.", size=8)
    data = doc.tobytes()
    doc.close()
    return data


def build_two_column() -> bytes:
    """One page whose text is laid out in two narrow columns."""
    doc = pymupdf.open()
    page = doc.new_page()
    left = ["The left column comes first.", "It continues here."]
    right = ["The right column comes second.", "It ends here."]
    for i, text in enumerate(left):
        _write(page, 100 + i * 13, text, x=50)
    for i, text in enumerate(right):
        _write(page, 100 + i * 13, text, x=330)
    data = doc.tobytes()
    doc.close()
    return data


def build_scanned() -> bytes:
    """A page with only an image and no text layer."""
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(72, 72, 300, 300), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def build_encrypted() -> bytes:
    doc = pymupdf.open()
    _write(doc.new_page(), 100, "Secret manuscript text.")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")
    doc.close()
    return data


@pytest.fixture
def paper_pdf() -> bytes:
    return build_paper()


@pytest.fixture
def layout_pdf() -> bytes:
    return build_layout_paper()


@pytest.fixture
def two_column_pdf() -> bytes:
    return build_two_column()


@pytest.fixture
def scanned_pdf() -> bytes:
    return build_scanned()


@pytest.fixture
def encrypted_pdf() -> bytes:
    return build_encrypted()
