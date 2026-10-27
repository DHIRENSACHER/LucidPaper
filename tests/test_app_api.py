import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "JournalRecommender")))
import app_flask

@pytest.fixture
def client():
    app_flask.app.config["TESTING"] = True
    with app_flask.app.test_client() as client:
        yield client

def test_api_database_status(client):
    res = client.get("/api/database/status")
    assert res.status_code == 200
    data = res.get_json()
    assert "db_exists" in data
    assert "sync_interval_days" in data

def test_api_database_settings(client):
    res = client.post("/api/database/settings", json={"interval_days": 45, "auto_sync": False})
    assert res.status_code == 200
    data = res.get_json()
    assert data["sync_interval_days"] == 45
    assert not data["auto_sync_enabled"]

def test_api_rate_paper(client):
    res = client.post("/api/rate-paper", json={
        "title": "Quantum Error Correction via Surface Codes",
        "abstract": "We present a scalable fault-tolerant quantum error correction protocol achieving a 1.2% threshold."
    })
    assert res.status_code == 200
    data = res.get_json()
    assert "overall_score" in data
    assert "decision" in data
    assert "radar_data" in data
    assert "dimensions" in data
    assert "id" in data
    assert data["id"] > 0

def test_api_rate_paper_validation(client):
    res = client.post("/api/rate-paper", json={"title": "", "abstract": ""})
    assert res.status_code == 400

def test_api_evaluations_history(client):
    res = client.get("/api/evaluations/history")
    assert res.status_code == 200
    data = res.get_json()
    assert "history" in data
    assert "total" in data

def test_api_keywords_wordcloud(client):
    res = client.post("/api/keywords/wordcloud", json={
        "title": "Attention U-Net for Medical Segmentation",
        "abstract": "We evaluate attention-gated 3D U-Net on MRI brain scans achieving a high Dice score.",
        "top_k": 10
    })
    assert res.status_code == 200
    data = res.get_json()
    assert "keywords" in data
    assert len(data["keywords"]) > 0
    assert "text" in data["keywords"][0]
    assert "size" in data["keywords"][0]

def test_integrated_api_proofread(client):
    res = client.post("/api/proofread", json={"text": "This is a clean academic sentence. The model sitted down."})
    assert res.status_code == 200
    data = res.get_json()
    assert "summary" in data
    assert "results" in data
    assert len(data["results"]) >= 1

def test_integrated_api_proofread_status(client):
    res = client.get("/api/proofread/status")
    assert res.status_code == 200
    data = res.get_json()
    assert "available" in data
    assert "model_loaded" in data
