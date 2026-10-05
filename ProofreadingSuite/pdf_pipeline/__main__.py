"""
Command-line use:  python -m pdf_pipeline paper.pdf [--sentences]

Prints the structured document as JSON, or one sentence per line with
--sentences.
"""
import argparse
import json
import sys

from . import PDFIngestionError, ingest_pdf


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract structured text from a digital PDF manuscript.")
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument("--sentences", action="store_true", help="Print proofreadable sentences only")
    args = parser.parse_args()

    try:
        doc = ingest_pdf(args.pdf)
    except PDFIngestionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.sentences:
        for sentence in doc.proofreadable_sentences():
            print(f"[p{sentence.page}] {sentence.text}")
    else:
        print(json.dumps(doc.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
