"""
PDF ingestion entry point.

    extract (PyMuPDF lines) -> clean (noise removal) -> structure (sections,
    paragraphs) -> sentences (academic-aware splitting)

Usage:
    doc = ingest_pdf("paper.pdf")
    for sentence in doc.proofreadable_sentences():
        ...
"""
from dataclasses import asdict, dataclass, field
from typing import Iterator, List, Optional

from .clean import remove_noise
from .errors import EmptyPDFError
from .extract import PDFSource, extract_lines, open_pdf
from .sentences import split_sentences
from .structure import build_structure

DEFAULT_MAX_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_PAGES = 100


@dataclass
class Sentence:
    text: str
    page: int


@dataclass
class ParagraphOut:
    page: int
    text: str
    sentences: List[Sentence]


@dataclass
class SectionOut:
    heading: str
    page: int
    level: int           # 1 = section, 2 = subsection / run-in paragraph heading
    proofread: bool
    paragraphs: List[ParagraphOut]

    def sentences(self) -> List[Sentence]:
        return [s for p in self.paragraphs for s in p.sentences]


@dataclass
class Document:
    title: Optional[str]
    page_count: int
    sections: List[SectionOut]
    metadata: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def proofreadable_sentences(self) -> Iterator[Sentence]:
        for section in self.sections:
            if section.proofread:
                yield from section.sentences()

    def to_dict(self) -> dict:
        return asdict(self)


def ingest_pdf(source: PDFSource,
               max_bytes: int = DEFAULT_MAX_BYTES,
               max_pages: int = DEFAULT_MAX_PAGES) -> Document:
    """
    Turns a digital PDF (path or bytes) into a structured Document.

    Raises a PDFIngestionError subclass for unreadable, encrypted, scanned,
    oversized or empty PDFs.
    """
    pdf = open_pdf(source, max_bytes=max_bytes, max_pages=max_pages)
    try:
        page_count = pdf.page_count
        meta = pdf.metadata or {}
        lines, warnings = extract_lines(pdf)
    finally:
        pdf.close()

    lines = remove_noise(lines, page_count)
    if not lines:
        raise EmptyPDFError("No body text remained after removing headers, captions and tables.")

    title, sections, info = build_structure(lines)
    if not sections:
        raise EmptyPDFError("No body text was found in this PDF.")

    out_sections = []
    for section in sections:
        paragraphs = [
            ParagraphOut(p.page, p.text, [Sentence(s, p.page) for s in split_sentences(p.text)])
            for p in section.paragraphs
        ]
        out_sections.append(SectionOut(section.heading, section.page, section.level,
                                       section.proofread, paragraphs))

    if info["references_removed"]:
        warnings.append("References section and anything after it were excluded.")

    return Document(
        title=title or (meta.get("title") or None),
        page_count=page_count,
        sections=out_sections,
        metadata={"author": meta.get("author") or None, **info},
        warnings=warnings,
    )
