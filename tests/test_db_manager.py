import os
import shutil
import tempfile
import numpy as np
import pytest
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "JournalRecommender")))
import db_manager
import faiss

@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)

def test_db_init_and_cache_validity(temp_dir):
    db_path = os.path.join(temp_dir, "test.db")
    idx_path = os.path.join(temp_dir, "test.index")

    # Initially before init, cache is invalid
    assert not db_manager.is_cache_valid(db_path, idx_path)

    # Init database
    db_manager.init_db(db_path)
    status = db_manager.get_cache_status(db_path, idx_path)
    assert status["db_exists"]
    assert not status["index_exists"]
    assert not status["is_valid"]
    assert status["journal_count"] == 0

def test_save_and_load_journals_and_faiss(temp_dir):
    db_path = os.path.join(temp_dir, "test.db")
    idx_path = os.path.join(temp_dir, "test.index")

    # Create dummy FAISS index
    dim = 768
    index = faiss.IndexFlatIP(dim)
    vectors = np.random.rand(3, dim).astype(np.float32)
    faiss.normalize_L2(vectors)
    index.add(vectors)

    dummy_journals = [
        {
            "id": "https://openalex.org/S1",
            "display_name": "Nature Machine Intelligence",
            "abbreviated_title": "Nat Mach Intell",
            "host_organization_name": "Nature Portfolio",
            "issn_l": "2522-5839",
            "homepage_url": "https://www.nature.com/natmachintell",
            "works_count": 2500,
            "cited_by_count": 80000,
            "description": "High-impact artificial intelligence and machine learning research."
        },
        {
            "id": "https://openalex.org/S2",
            "display_name": "IEEE Transactions on Pattern Analysis and Machine Intelligence",
            "abbreviated_title": "IEEE TPAMI",
            "host_organization_name": "IEEE Computer Society",
            "issn_l": "0162-8828",
            "homepage_url": "https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=34",
            "works_count": 12000,
            "cited_by_count": 950000,
            "description": "Top-tier computer vision and pattern recognition venue."
        },
        {
            "id": "https://openalex.org/S3",
            "display_name": "Journal of Machine Learning Research",
            "abbreviated_title": "JMLR",
            "host_organization_name": "Microtome Publishing",
            "issn_l": "1532-4435",
            "homepage_url": "http://www.jmlr.org/",
            "works_count": 8500,
            "cited_by_count": 600000,
            "description": "Premier open-access machine learning journal."
        }
    ]

    db_manager.save_journals_and_index(dummy_journals, index, db_path, idx_path)

    # Cache should now be valid
    assert db_manager.is_cache_valid(db_path, idx_path)

    status = db_manager.get_cache_status(db_path, idx_path)
    assert status["is_valid"]
    assert status["journal_count"] == 3
    assert status["days_until_sync"] > 29

    # Load journals from DB
    loaded = db_manager.load_all_journals(db_path)
    assert len(loaded) == 3
    names = [j["display_name"] for j in loaded]
    assert "Nature Machine Intelligence" in names
    assert "JMLR" in [j["abbreviated_title"] for j in loaded]

    # Load FAISS index from disk
    loaded_index = db_manager.load_faiss_index(idx_path)
    assert loaded_index.ntotal == 3

def test_paper_evaluation_persistence(temp_dir):
    db_path = os.path.join(temp_dir, "test.db")
    db_manager.init_db(db_path)

    eval_data = {
        "title": "A Novel Method for Distributed Learning",
        "abstract": "We propose a decentralized optimization framework that converges in linear time.",
        "overall_score": 7.8,
        "decision": "Accept",
        "confidence": 4,
        "dimensions": {
            "clarity": {"score": 8.0, "feedback": "Well written"},
            "novelty": {"score": 8.5, "feedback": "Novel framework"},
            "soundness": {"score": 7.5, "feedback": "Rigorous proof"},
            "empirical": {"score": 7.0, "feedback": "Good baselines"},
            "impact": {"score": 8.0, "feedback": "Broad applications"}
        },
        "strengths": ["Clear convergence proof", "Comprehensive baselines"],
        "weaknesses": ["Ablation on learning rates missing"],
        "checklist": [{"item": "Code release provided", "status": "pass"}]
    }

    eval_id = db_manager.save_paper_evaluation(eval_data, db_path)
    assert eval_id > 0

    history = db_manager.get_paper_evaluations(limit=10, db_path=db_path)
    assert len(history) == 1
    assert history[0]["id"] == eval_id
    assert history[0]["title"] == "A Novel Method for Distributed Learning"
    assert history[0]["decision"] == "Accept"
    assert history[0]["dimensions"]["novelty"]["score"] == 8.5
    assert len(history[0]["strengths"]) == 2

def test_sync_settings_update(temp_dir):
    db_path = os.path.join(temp_dir, "test.db")
    db_manager.init_db(db_path)

    updated = db_manager.update_sync_settings(interval_days=60, auto_sync=False, db_path=db_path)
    assert updated["sync_interval_days"] == 60
    assert not updated["auto_sync_enabled"]
