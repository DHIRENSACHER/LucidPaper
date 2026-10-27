# LucidPaper

Integrated, privacy-preserving academic research and proofreading suite.

## Applications

1. **AI Journal Recommender & ICML Paper Review Suite**
   - Web UI: [http://localhost:5020](http://localhost:5020)
   - Offline-first semantic journal matching (FAISS + SQLite cache of 1,000+ indexed journals)
   - ICML-style 5-factor manuscript evaluation & radar scorecard
   - Hybrid keyword extraction (YAKE + TF-IDF + Embeddings)

2. **Federated Academic Proofreading Suite**
   - Web UI: [http://localhost:5021](http://localhost:5021)
   - Privacy-preserving manuscript and PDF proofreading
   - Local federated DistilBERT model inference

## Quick Start

### Run both applications concurrently:
```bash
python3 run.py
```

### Run individual modules:
```bash
# Journal Recommender only (port 5020)
python3 run.py --recommender

# Proofreading Suite only (port 5021)
python3 run.py --proofread
```

### Run tests:
```bash
# Journal Recommender & Evaluator tests (18 tests)
pytest tests

# Proofreading Suite tests (34 tests)
pytest ProofreadingSuite/tests
```
