import io
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent.parent
if sys.path[0] != str(SUITE_DIR):
    sys.path.insert(0, str(SUITE_DIR))

import pytest

import app as app_module


@pytest.fixture
def client(monkeypatch):
    # Force "model unavailable" so tests never load torch or the 268 MB model.
    monkeypatch.setattr(app_module, "_model_state", (None, None, None))
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def _upload(client, data, filename="paper.pdf"):
    return client.post("/api/proofread/pdf", data={"file": (io.BytesIO(data), filename)},
                       content_type="multipart/form-data")


def test_pdf_upload_returns_sections_with_pages(client, paper_pdf):
    response = _upload(client, paper_pdf)
    assert response.status_code == 200
    body = response.get_json()
    assert body["document"]["title"] == "A Study of Federated Proofreading"
    assert body["document"]["page_count"] == 2
    assert [(s["heading"], s["level"]) for s in body["sections"]] == [
        ("Abstract", 1), ("Introduction", 1), ("Methods", 1)
    ]
    assert body["summary"] == {"total_sentences": 7, "flagged_sentences": 0,
                               "model_available": False, "sections": 3}
    first = body["sections"][0]["results"][0]
    assert first == {
        "sentence": "Academic writing quality matters.",
        "verdict": "unchecked",
        "confidence": None,
        "note": "Proofreading model unavailable",
        "attributions": [],
        "reasoning": None,
        "page": 1,
    }


def test_pdf_upload_counts_flagged_sentences(client, paper_pdf, monkeypatch):
    def fake_analyze(sentences):
        return [{"sentence": s, "verdict": "error" if "hyphenation" in s else "acceptable",
                 "confidence": 0.9, "note": None} for s in sentences]
    monkeypatch.setattr(app_module, "analyze_sentences", fake_analyze)
    body = _upload(client, paper_pdf).get_json()
    assert body["summary"]["flagged_sentences"] == 1


@pytest.mark.parametrize("data,filename,status", [
    (b"%PDF-broken", "paper.pdf", 422),
    (b"plain text", "notes.txt", 400),
])
def test_pdf_upload_rejects_bad_files(client, data, filename, status):
    response = _upload(client, data, filename)
    assert response.status_code == status
    assert "error" in response.get_json()


def test_pdf_upload_reports_scanned(client, scanned_pdf):
    response = _upload(client, scanned_pdf)
    assert response.status_code == 422
    assert "scanned" in response.get_json()["error"]


def test_pdf_upload_requires_file(client):
    response = client.post("/api/proofread/pdf", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_text_endpoint_uses_academic_splitter(client):
    response = client.post("/api/proofread", json={"text": "Smith et al. found this. It works."})
    body = response.get_json()
    assert [r["sentence"] for r in body["results"]] == ["Smith et al. found this.", "It works."]
    assert body["summary"]["total_sentences"] == 2


def test_text_endpoint_rejects_empty(client):
    assert client.post("/api/proofread", json={"text": "  "}).status_code == 400


def test_text_endpoint_returns_grounding_metadata(client):
    text = (
        "Federated optimization across medical centers. "
        "The criteria were verified on decentralized data."
    )
    response = client.post("/api/proofread", json={"text": text})
    assert response.status_code == 200
    body = response.get_json()
    assert "grounding" in body
    assert body["grounding"]["sentence_count"] == 2


def test_rewrite_endpoint_returns_contextual_replacement(client):
    response = client.post("/api/proofread/rewrite", json={
        "sentence": "The criteria was evaluated across hospitals [1].",
        "section_heading": "3. Methodology",
        "prev_sentence": "We collected patient records.",
        "title": "Clinical Research Study",
    })
    assert response.status_code == 200
    body = response.get_json()
    assert "replacement" in body
    assert "criteria were" in body["replacement"]
    assert "[1]" in body["replacement"]
    assert "diff" in body
    assert "Methodology" in body["grounding_chip"]
