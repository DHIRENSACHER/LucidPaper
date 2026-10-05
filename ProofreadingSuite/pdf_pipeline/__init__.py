"""PDF ingestion pipeline: digital PDF manuscript -> structured, proofreadable sentences."""
from .errors import (EmptyPDFError, EncryptedPDFError, InvalidPDFError, PDFIngestionError,
                     PDFTooLargeError, ScannedPDFError)
from .pipeline import Document, ingest_pdf
from .sentences import split_sentences

__all__ = [
    "ingest_pdf", "Document", "split_sentences",
    "PDFIngestionError", "InvalidPDFError", "EncryptedPDFError",
    "ScannedPDFError", "PDFTooLargeError", "EmptyPDFError",
]
