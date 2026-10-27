"""
Flask web interface for the privacy-preserving academic proofreading module.
"""
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from pdf_pipeline import PDFIngestionError, ingest_pdf, split_sentences
from pdf_pipeline.pipeline import DEFAULT_MAX_BYTES

try:
    from reasoning import compute_word_attributions, diagnose_sentence, explain_with_shap
except ImportError:
    from .reasoning import compute_word_attributions, diagnose_sentence, explain_with_shap

try:
    from academic_normalizer import sanitize_academic_sentence
except ImportError:
    from .academic_normalizer import sanitize_academic_sentence

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = DEFAULT_MAX_BYTES + 1024 * 1024  # PDF limit + form overhead

# --- Load Real Federated Model ---
MODEL_DIR = Path(__file__).resolve().parent / "saved_model"
MAX_LENGTH = 64

_model_state = None


def get_model():
    """
    Loads the federated DistilBERT model once and returns (tokenizer, model, device).

    Returns (None, None, None) when the model files or torch/transformers are
    missing, so text and PDF extraction still work without the model.
    """
    global _model_state
    if _model_state is not None:
        return _model_state
    _model_state = (None, None, None)
    if not MODEL_DIR.exists():
        print("[WARNING] Model not found. Run federated_grammar_check.py first!")
        return _model_state
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError:
        print("[WARNING] torch/transformers not installed; proofreading model disabled.")
        return _model_state
    print("[INFO] Loading real federated model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    _model_state = (tokenizer, model, device)
    return _model_state


def analyze_sentences(sentences):
    """Runs each sentence through the real DistilBERT global model with explainability."""
    tokenizer, model, device = get_model()
    if model is None:
        return [{"sentence": s, "verdict": "unchecked", "confidence": None,
                 "note": "Proofreading model unavailable", "attributions": [], "reasoning": None}
                for s in sentences]

    import torch
    import torch.nn.functional as F

    results = []
    for sentence in sentences:
        # Pre-inference academic sanitization:
        # Strips bracketed citations (e.g. [2], [11]) and normalizes metric clauses (e.g. 1.5%)
        # so general English grammar models do not falsely flag standard academic prose,
        # while keeping the original manuscript sentence intact for display and highlighting.
        sanitized_sentence = sanitize_academic_sentence(sentence)
        eval_sentence = sanitized_sentence if sanitized_sentence else sentence

        inputs = tokenizer(
            eval_sentence, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits
            probs = F.softmax(logits, dim=-1).squeeze(0)

        pred_label = int(torch.argmax(probs).item())
        confidence = round(float(probs[pred_label].item()), 4)

        # 1 = Acceptable, 0 = Unacceptable (CoLA dataset standard)
        verdict = "acceptable" if pred_label == 1 else "error"

        # Compute token attributions and linguistic diagnostic reasoning for errors
        attributions = []
        reasoning_data = None
        if verdict == "error":
            try:
                attributions = compute_word_attributions(sentence, model, tokenizer, device, target_class=0)
                reasoning_data = diagnose_sentence(sentence, attributions)
            except Exception as e:
                print(f"[WARNING] Explainability computation failed: {e}")

        results.append({
            "sentence": sentence,
            "verdict": verdict,
            "confidence": confidence,
            "note": "Flagged by federated model" if verdict == "error" else None,
            "attributions": attributions,
            "reasoning": reasoning_data,
        })

    return results


def summarize(results):
    return {
        "total_sentences": len(results),
        "flagged_sentences": sum(1 for r in results if r["verdict"] == "error"),
        "model_available": get_model()[1] is not None,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/proofread", methods=["POST"])
def api_proofread():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please provide text in the request body."}), 400

    results = analyze_sentences(split_sentences(text))
    return jsonify({"summary": summarize(results), "results": results})


@app.route("/api/proofread/explain-shap", methods=["POST"])
def api_proofread_explain_shap():
    payload = request.get_json(silent=True) or {}
    sentence = payload.get("sentence", "").strip()
    if not sentence:
        return jsonify({"error": "Please provide 'sentence' in request body."}), 400

    tokenizer, model, device = get_model()
    if model is None:
        return jsonify({"error": "Model is not available."}), 503

    shap_result = explain_with_shap(sentence, model, tokenizer, device)
    return jsonify(shap_result)


@app.route("/api/proofread/pdf", methods=["POST"])
def api_proofread_pdf():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"error": "Please upload a PDF file in the 'file' field."}), 400
    if not upload.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only .pdf files are supported."}), 400

    try:
        document = ingest_pdf(upload.read())
    except PDFIngestionError as exc:
        return jsonify({"error": str(exc)}), 422

    sections, all_results = [], []
    for section in document.sections:
        sentences = section.sentences()
        results = analyze_sentences([s.text for s in sentences]) if section.proofread else [
            {"sentence": s.text, "verdict": "skipped", "confidence": None, "note": None}
            for s in sentences
        ]
        for result, sentence in zip(results, sentences):
            result["page"] = sentence.page
        all_results.extend(r for r in results if r["verdict"] != "skipped")
        sections.append({"heading": section.heading, "page": section.page, "level": section.level,
                         "proofread": section.proofread, "results": results})

    summary = summarize(all_results)
    summary["sections"] = len(sections)
    return jsonify({
        "document": {
            "filename": upload.filename,
            "title": document.title,
            "page_count": document.page_count,
            "warnings": document.warnings,
        },
        "summary": summary,
        "sections": sections,
    })


@app.errorhandler(413)
def file_too_large(_error):
    limit_mb = DEFAULT_MAX_BYTES // (1024 * 1024)
    return jsonify({"error": f"File is too large. The limit is {limit_mb} MB."}), 413


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5021))
    get_model()
    app.run(debug=True, port=port)
