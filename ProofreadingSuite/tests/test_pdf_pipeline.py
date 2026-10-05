import pymupdf
import pytest

from pdf_pipeline import (EmptyPDFError, EncryptedPDFError, InvalidPDFError, PDFTooLargeError,
                          ScannedPDFError, ingest_pdf)
from pdf_pipeline.clean import join_lines, normalize_text


def _all_text(doc):
    return " ".join(p.text for s in doc.sections for p in s.paragraphs)


def test_title_and_sections(paper_pdf):
    doc = ingest_pdf(paper_pdf)
    assert doc.title == "A Study of Federated Proofreading"
    assert doc.page_count == 2
    assert [s.heading for s in doc.sections] == ["Abstract", "Introduction", "Methods"]
    assert [s.page for s in doc.sections] == [1, 1, 2]


def test_noise_is_removed(paper_pdf):
    text = _all_text(ingest_pdf(paper_pdf))
    for noise in ["Journal of Test Studies", "Jane Doe", "Figure 1", "mc^2", "J. Smith", "2020"]:
        assert noise not in text


def test_references_and_front_matter_flags(paper_pdf):
    doc = ingest_pdf(paper_pdf)
    assert doc.metadata["references_removed"] is True
    assert doc.metadata["front_matter_removed"] is True
    assert any("References" in w for w in doc.warnings)


def test_dehyphenation_and_sentences_keep_pages(paper_pdf):
    doc = ingest_pdf(paper_pdf)
    sentences = list(doc.proofreadable_sentences())
    texts = [s.text for s in sentences]
    assert "This paper studies hyphenation in extracted text." in texts
    assert "Prior work by Smith et al. shows improvements, e.g. in clarity." in texts
    assert "As shown in Fig. 2 the model converges quickly." in texts
    assert {s.page for s in sentences if s.text.startswith("We train")} == {2}


def test_to_dict_is_json_ready(paper_pdf):
    data = ingest_pdf(paper_pdf).to_dict()
    assert data["sections"][0]["paragraphs"][0]["sentences"][0] == {
        "text": "Academic writing quality matters.", "page": 1
    }


def test_subsections_and_run_in_headings(layout_pdf):
    doc = ingest_pdf(layout_pdf)
    assert [(s.heading, s.level) for s in doc.sections] == [
        ("Introduction", 1), ("Background Details", 2), ("Residual Dropout", 2),
        ("Results", 1), ("GLUE", 1),
    ]
    assert doc.sections[2].sentences()[0].text == "We apply dropout to every layer."


def test_bold_emphasis_is_not_a_heading():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "BERT", fontsize=10, fontname="hebo")
    page.insert_text((102, 100), "is a language representation model.", fontsize=10)
    doc = ingest_pdf(pdf.tobytes())
    assert [s.heading for s in doc.sections] == ["Body"]
    assert [s.text for s in doc.proofreadable_sentences()] == ["BERT is a language representation model."]


def test_figure_labels_and_footnotes_removed(layout_pdf):
    text = _all_text(ingest_pdf(layout_pdf))
    assert "Encoder" not in text and "Decoder" not in text
    assert "project website" not in text


def test_two_column_reading_order(two_column_pdf):
    texts = [s.text for s in ingest_pdf(two_column_pdf).proofreadable_sentences()]
    assert texts == [
        "The left column comes first.", "It continues here.",
        "The right column comes second.", "It ends here.",
    ]


def test_accepts_file_path(tmp_path, paper_pdf):
    path = tmp_path / "paper.pdf"
    path.write_bytes(paper_pdf)
    assert ingest_pdf(path).title == "A Study of Federated Proofreading"


def test_inline_ieee_abstract_and_keywords():
    pdf = pymupdf.open()
    page = pdf.new_page()
    # Base-14 fonts cannot encode an em dash, so use a Unicode font via TextWriter.
    writer, font = pymupdf.TextWriter(page.rect), pymupdf.Font("cjk")
    writer.append((72, 100), "Abstract—We study proofreading of papers.", font=font, fontsize=10)
    writer.append((72, 140), "Index Terms—grammar, federated learning", font=font, fontsize=10)
    writer.append((72, 180), "I. INTRODUCTION", font=font, fontsize=10)
    writer.append((72, 200), "Papers need careful editing.", font=font, fontsize=10)
    writer.write_text(page)
    doc = ingest_pdf(pdf.tobytes())
    assert [(s.heading, s.proofread) for s in doc.sections] == [
        ("Abstract", True), ("Index Terms", False), ("Introduction", True)
    ]
    assert [s.text for s in doc.proofreadable_sentences()] == [
        "We study proofreading of papers.", "Papers need careful editing."
    ]


def test_document_without_headings_becomes_body():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "Plain text without any headings. It still works.", fontsize=10)
    doc = ingest_pdf(pdf.tobytes())
    assert [s.heading for s in doc.sections] == ["Body"]
    assert doc.title is None


def test_rejects_invalid_bytes():
    with pytest.raises(InvalidPDFError):
        ingest_pdf(b"this is not a pdf")


def test_rejects_missing_file(tmp_path):
    with pytest.raises(InvalidPDFError):
        ingest_pdf(tmp_path / "missing.pdf")


def test_rejects_encrypted(encrypted_pdf):
    with pytest.raises(EncryptedPDFError):
        ingest_pdf(encrypted_pdf)


def test_rejects_scanned(scanned_pdf):
    with pytest.raises(ScannedPDFError):
        ingest_pdf(scanned_pdf)


def test_rejects_too_large(paper_pdf):
    with pytest.raises(PDFTooLargeError):
        ingest_pdf(paper_pdf, max_bytes=100)
    with pytest.raises(PDFTooLargeError):
        ingest_pdf(paper_pdf, max_pages=1)


def test_rejects_blank_pdf():
    pdf = pymupdf.open()
    pdf.new_page()
    with pytest.raises(ScannedPDFError):
        ingest_pdf(pdf.tobytes())


def test_rejects_pdf_with_only_noise():
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 100), "x = 3 + 4 * 5 (1)", fontsize=10)
    with pytest.raises(EmptyPDFError):
        ingest_pdf(pdf.tobytes())


def test_normalize_and_join_helpers():
    assert normalize_text("efﬁcient­  text ") == "efficient text"
    assert join_lines(["state-of-", "the-art"]) == "state-of-the-art"
    assert join_lines(["Bi-", "Directional"]) == "Bi- Directional"
    assert join_lines(["one", "", "two"]) == "one two"
