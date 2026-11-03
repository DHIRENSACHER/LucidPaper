"""
Offline Model Downloader for Academic Sentence Generator.

Downloads and saves a compact Seq2Seq model (e.g. google/flan-t5-small or google/flan-t5-base)
into ProofreadingSuite/saved_correction_model/ so it operates 100% offline without
requiring runtime internet access.
"""
import argparse
import sys
from pathlib import Path


DEFAULT_MODEL = "google/flan-t5-small"
TARGET_DIR = Path(__file__).resolve().parent / "saved_correction_model"


def download_model(model_name: str = DEFAULT_MODEL, target_dir: Path = TARGET_DIR):
    print(f"[INFO] Target offline directory: {target_dir}")
    print(f"[INFO] Downloading model: {model_name}...")

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        print("[ERROR] transformers not installed. Please run pip install transformers")
        sys.exit(1)

    target_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(str(target_dir))

    print("[INFO] Downloading model weights...")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.save_pretrained(str(target_dir))

    print(f"[SUCCESS] Offline model ready at: {target_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download offline sentence generator model.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Hugging Face model identifier (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()
    download_model(model_name=args.model)
