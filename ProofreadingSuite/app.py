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

try:
    from paper_grounding import (
        DocumentGroundingContext,
        SentenceContext,
        build_document_grounding_from_sections,
        build_text_grounding,
        classify_section_role,
    )
    from sentence_generator import generate_contextual_correction
    from quality_gate import verify_and_score_candidate
except ImportError:
    from .paper_grounding import (
        DocumentGroundingContext,
        SentenceContext,
        build_document_grounding_from_sections,
        build_text_grounding,
        classify_section_role,
    )
    from .sentence_generator import generate_contextual_correction
    from .quality_gate import verify_and_score_candidate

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


def analyze_sentences(sentences, grounding_context=None, start_idx=0):
    """Runs each sentence through the real DistilBERT global model with explainability and contextual recommendations."""
    tokenizer, model, device = get_model()
    if model is None:
        return [{"sentence": s, "verdict": "unchecked", "confidence": None,
                 "note": "Proofreading model unavailable", "attributions": [], "reasoning": None}
                for s in sentences]

    import torch
    import torch.nn.functional as F

    results = []
    for i, sentence in enumerate(sentences):
        global_idx = start_idx + i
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

        # Compute token attributions, linguistic diagnostic reasoning, and contextual recommendations for errors
        attributions = []
        reasoning_data = None
        recommendation_data = None
        if verdict == "error":
            try:
                attributions = compute_word_attributions(sentence, model, tokenizer, device, target_class=0)
                reasoning_data = diagnose_sentence(sentence, attributions)
            except Exception as e:
                print(f"[WARNING] Explainability computation failed: {e}")

            # Contextual sentence generation & closed-loop verification
            try:
                sent_ctx = grounding_context.get_context_for_index(global_idx) if grounding_context else None
                gen_result = generate_contextual_correction(
                    sentence,
                    sentence_ctx=sent_ctx,
                    doc_ctx=grounding_context,
                    diagnostic=reasoning_data,
                )

                def eval_candidate(cand_text):
                    eval_s = sanitize_academic_sentence(cand_text) or cand_text
                    cand_in = tokenizer(eval_s, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt")
                    cand_in = {k: v.to(device) for k, v in cand_in.items()}
                    with torch.no_grad():
                        c_logits = model(**cand_in).logits
                        c_probs = F.softmax(c_logits, dim=-1).squeeze(0)
                    c_pred = int(torch.argmax(c_probs).item())
                    return {
                        "verdict": "acceptable" if c_pred == 1 else "error",
                        "confidence": round(float(c_probs[c_pred].item()), 4),
                    }

                verified = verify_and_score_candidate(
                    original=sentence,
                    replacement=gen_result["replacement_sentence"],
                    sentence_ctx=sent_ctx,
                    doc_ctx=grounding_context,
                    classifier_eval_fn=eval_candidate,
                )
                recommendation_data = {
                    "replacement": verified["replacement"],
                    "is_acceptable": verified["is_acceptable"],
                    "confidence": verified["confidence"],
                    "diff": verified["word_diff"],
                    "grounding_chip": verified["grounding_chip"],
                    "generator_mode": gen_result.get("generator_mode", "rule_guided"),
                    "citation_integrity": verified["citation_integrity"],
                }
            except Exception as e:
                print(f"[WARNING] Contextual recommendation failed: {e}")

        results.append({
            "sentence": sentence,
            "verdict": verdict,
            "confidence": confidence,
            "note": "Flagged by federated model" if verdict == "error" else None,
            "attributions": attributions,
            "reasoning": reasoning_data,
            "recommendation": recommendation_data,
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


@app.route("/api/proofread/status", methods=["GET"])
def api_proofread_status():
    tok, model, dev = get_model()
    return jsonify({
        "available": True,
        "model_loaded": model is not None,
        "device": str(dev) if dev else "cpu"
    })


@app.route("/api/proofread", methods=["POST"])
def api_proofread():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please provide text in the request body."}), 400

    sentences = split_sentences(text)
    grounding = build_text_grounding(sentences)
    try:
        results = analyze_sentences(sentences, grounding_context=grounding)
    except TypeError:
        results = analyze_sentences(sentences)
    return jsonify({"summary": summarize(results), "results": results, "grounding": grounding.to_dict()})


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


@app.route("/api/proofread/rewrite", methods=["POST"])
def api_proofread_rewrite():
    payload = request.get_json(silent=True) or {}
    sentence = payload.get("sentence", "").strip()
    if not sentence:
        return jsonify({"error": "Please provide 'sentence' in request body."}), 400

    section_heading = payload.get("section_heading", "General")
    prev_sentence = payload.get("prev_sentence")
    next_sentence = payload.get("next_sentence")
    paper_title = payload.get("title")

    sent_ctx = SentenceContext(
        sentence_idx=0,
        section_heading=section_heading,
        section_role=classify_section_role(section_heading),
        prev_sentence=prev_sentence,
        next_sentence=next_sentence,
    )
    doc_ctx = DocumentGroundingContext(
        title=paper_title,
    )

    gen_result = generate_contextual_correction(
        sentence,
        sentence_ctx=sent_ctx,
        doc_ctx=doc_ctx,
    )

    tokenizer, model, device = get_model()
    classifier_fn = None
    if model is not None and tokenizer is not None:
        import torch
        import torch.nn.functional as F

        def classifier_fn(cand_text):
            eval_s = sanitize_academic_sentence(cand_text) or cand_text
            cand_in = tokenizer(eval_s, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt")
            cand_in = {k: v.to(device) for k, v in cand_in.items()}
            with torch.no_grad():
                c_logits = model(**cand_in).logits
                c_probs = F.softmax(c_logits, dim=-1).squeeze(0)
            c_pred = int(torch.argmax(c_probs).item())
            return {
                "verdict": "acceptable" if c_pred == 1 else "error",
                "confidence": round(float(c_probs[c_pred].item()), 4),
            }

    verified = verify_and_score_candidate(
        original=sentence,
        replacement=gen_result["replacement_sentence"],
        sentence_ctx=sent_ctx,
        doc_ctx=doc_ctx,
        classifier_eval_fn=classifier_fn,
    )

    return jsonify({
        "replacement": verified["replacement"],
        "is_acceptable": verified["is_acceptable"],
        "confidence": verified["confidence"],
        "diff": verified["word_diff"],
        "grounding_chip": verified["grounding_chip"],
        "generator_mode": gen_result.get("generator_mode", "rule_guided"),
        "citation_integrity": verified["citation_integrity"],
    })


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

    # Assemble structured sections to build whole-paper grounding
    raw_sections = [
        {
            "heading": section.heading,
            "page": section.page,
            "level": section.level,
            "proofread": section.proofread,
            "sentences": [s.text for s in section.sentences()],
        }
        for section in document.sections
    ]
    grounding, flat_sentences = build_document_grounding_from_sections(raw_sections, title=document.title)

    sections, all_results = [], []
    current_flat_idx = 0
    for section in document.sections:
        sentences = section.sentences()
        sec_texts = [s.text for s in sentences]
        if section.proofread:
            try:
                results = analyze_sentences(sec_texts, grounding_context=grounding, start_idx=current_flat_idx)
            except TypeError:
                results = analyze_sentences(sec_texts)
        else:
            results = [
                {"sentence": s.text, "verdict": "skipped", "confidence": None, "note": None}
                for s in sentences
            ]
        for result, sentence in zip(results, sentences):
            result["page"] = sentence.page
        all_results.extend(r for r in results if r["verdict"] != "skipped")
        sections.append({"heading": section.heading, "page": section.page, "level": section.level,
                         "proofread": section.proofread, "results": results})
        current_flat_idx += len(sentences)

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
        "grounding": grounding.to_dict(),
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
