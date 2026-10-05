"""
Exceptions raised by the PDF ingestion pipeline.

All of them derive from PDFIngestionError so callers (e.g. the Flask API) can
catch one type and report `str(exc)` back to the user.
"""


class PDFIngestionError(Exception):
    """Base class for every ingestion failure that should be shown to the user."""


class InvalidPDFError(PDFIngestionError):
    """The input is not a readable PDF file."""


class EncryptedPDFError(PDFIngestionError):
    """The PDF is password-protected."""


class ScannedPDFError(PDFIngestionError):
    """The PDF has no extractable text layer (scanned/image-only)."""


class PDFTooLargeError(PDFIngestionError):
    """The PDF exceeds the configured size or page limits."""


class EmptyPDFError(PDFIngestionError):
    """The PDF contains no usable body text after cleaning."""
