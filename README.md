# LucidPaper

Integrated, privacy-preserving academic research and proofreading suite.

## Applications & Web Services

1. **Unified LucidPaper Research Suite (Integrated All-in-One)**
   - Web UI: [http://localhost:5020](http://localhost:5020)
   - **Journal Discovery**: Offline semantic journal matching (FAISS + SQLite cache of 1,000+ indexed journals)
   - **ICML Paper Evaluation**: ICML-style 5-factor manuscript evaluation & interactive radar scorecard
   - **Concept Intelligence**: Hybrid keyword extraction (YAKE + TF-IDF + Sentence-Transformers)
   - **Federated Proofreader**: Privacy-preserving text & PDF manuscript proofreading, token saliency heatmaps, linguistic diagnostics, and deep SHAP attribution

2. **Standalone Federated Proofreading Suite**
   - Web UI: [http://localhost:5021](http://localhost:5021)
   - Dedicated standalone service with identical skeuomorphic design system and direct cross-navigation to port 5020.

## Quick Start

### Launch Unified Application (Port 5020):
```bash
python3 run.py
```

### Launch Both Unified Suite (5020) and Standalone Proofreader (5021):
```bash
python3 run.py --all
```

### Launch Standalone Proofreading Suite Only (Port 5021):
```bash
python3 run.py --proofread
```

### Run Automated Tests:
```bash
# Unified suite & Recommender tests (18 tests)
pytest tests

# Proofreading Suite tests (42 tests)
pytest ProofreadingSuite/tests
```
