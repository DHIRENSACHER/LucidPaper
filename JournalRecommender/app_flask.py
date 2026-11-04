"""
Flask-based AI Journal Recommender API
Migrated from Streamlit to provide a clean REST API with a custom frontend.
"""
# Force PyTorch backend - disable TensorFlow/Keras
import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TF warnings if it loads

import json
import random
import subprocess
import sys
import threading
from collections import Counter
from functools import lru_cache

import numpy as np
import requests
from flask import Flask, jsonify, render_template, request

# Phase 1 modules
try:
    import db_manager
    import icml_evaluator
    import keyword_extractor
except ImportError:
    from JournalRecommender import db_manager, icml_evaluator, keyword_extractor

# Phase 2 & Proofreading module integration
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROOF_DIR = os.path.join(ROOT_DIR, "ProofreadingSuite")
if PROOF_DIR not in sys.path:
    sys.path.insert(0, PROOF_DIR)

try:
    import app as proofreading_module
    from pdf_pipeline import PDFIngestionError, ingest_pdf, split_sentences
    from pdf_pipeline.pipeline import DEFAULT_MAX_BYTES as PROOF_MAX_BYTES
except ImportError:
    proofreading_module = None
    PDFIngestionError = Exception
    ingest_pdf = None
    split_sentences = lambda text: [text]
    PROOF_MAX_BYTES = 20 * 1024 * 1024

# Lazy imports for heavy libs
faiss = None
spacy = None
SentenceTransformer = None


def _lazy_imports():
    """Lazy import heavy libraries to speed up initial startup."""
    global faiss, spacy, SentenceTransformer
    if faiss is None:
        import faiss as _faiss
        faiss = _faiss
    if spacy is None:
        import spacy as _spacy
        spacy = _spacy
    if SentenceTransformer is None:
        from sentence_transformers import SentenceTransformer as _ST
        SentenceTransformer = _ST


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = PROOF_MAX_BYTES + 1024 * 1024  # 20 MB PDF limit + form overhead


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(413)
@app.errorhandler(500)
def handle_api_errors(e):
    """Ensure all API routes return JSON error structures rather than HTML pages."""
    if request.path.startswith("/api/"):
        code = getattr(e, "code", 500)
        desc = getattr(e, "description", str(e))
        return jsonify({"error": desc, "status_code": code}), code
    return e

# --- Global State ---
_state = {
    "nlp": None,
    "embedder": None,
    "journals": None,
    "index": None,
    "domains": [],
    "init_complete": False,
    "init_error": None,
    "syncing": False,
}
_lock = threading.Lock()


# ============================================================
# HELPER FUNCTIONS (Ported from app.py)
# ============================================================

def load_spacy_model():
    """Load spaCy model with fallback."""
    _lazy_imports()
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        print("Downloading spaCy model...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "--no-cache-dir", "en_core_web_sm"
            ])
            return spacy.load("en_core_web_sm")
        except Exception:
            try:
                subprocess.check_call([
                    sys.executable, "-m", "spacy", "download",
                    "en_core_web_sm", "--direct"
                ])
                return spacy.load("en_core_web_sm")
            except Exception:
                print("Using blank spaCy model as fallback.")
                return spacy.blank("en")


def load_embedder():
    """Load SentenceTransformer model."""
    _lazy_imports()
    try:
        return SentenceTransformer("allenai-specter")
    except Exception as e:
        print(f"Failed to load SentenceTransformer: {e}")
        # Fallback embedder
        class FallbackEmbedder:
            def encode(self, texts, convert_to_numpy=True):
                return np.random.rand(len(texts), 768).astype(np.float32)
        return FallbackEmbedder()


def fetch_openalex_journals(per_page: int = 200, max_pages: int = 5):
    """Fetch journal metadata from OpenAlex API."""
    journals = []
    cursor = "*"
    try:
        for _ in range(max_pages):
            params = {"per-page": per_page, "cursor": cursor}
            resp = requests.get(
                "https://api.openalex.org/journals",
                params=params,
                timeout=15
            )
            if resp.status_code != 200:
                print(f"OpenAlex API error: {resp.status_code}")
                break
            data = resp.json()
            journals.extend(data.get("results", []))
            cursor = data.get("meta", {}).get("next_cursor")
            if not cursor:
                break
        return journals
    except Exception as e:
        print(f"Failed to fetch journals: {e}")
        return []


def get_journal_domains(journal: dict) -> list:
    """Extract domain and field names from OpenAlex journal topics or concepts."""
    domains = set()
    # OpenAlex v2: topics hierarchy (field and domain)
    for t in journal.get("topics", []):
        field_name = t.get("field", {}).get("display_name")
        domain_name = t.get("domain", {}).get("display_name")
        if field_name:
            domains.add(field_name)
        if domain_name:
            domains.add(domain_name)
    # OpenAlex v1 fallback: x_concepts
    for c in journal.get("x_concepts", []):
        if c.get("level") == 0 and c.get("display_name"):
            domains.add(c["display_name"])
    return sorted(domains)


def extract_journal_domains(journals):
    """Extract top-level research domains from journals."""
    domains = set()
    for j in journals:
        domains.update(get_journal_domains(j))
    return sorted(domains)


def build_faiss_index(journals, model):
    """Build FAISS index over journal embeddings."""
    _lazy_imports()
    if not journals:
        print("No journals available to index")
        dim = 768
        return faiss.IndexFlatIP(dim)

    try:
        texts = [
            f"{j['display_name']} — {j.get('abbreviated_title', '')}\nScope: {j.get('description', '')}"
            for j in journals
        ]

        test_emb = model.encode(["test"], convert_to_numpy=True)
        dim = test_emb.shape[1]
        index = faiss.IndexFlatIP(dim)

        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embs = model.encode(batch, convert_to_numpy=True)
            faiss.normalize_L2(embs)
            index.add(embs)
            print(f"Indexed {min(i + batch_size, len(texts))}/{len(texts)} journals")

        return index
    except Exception as e:
        print(f"Error building index: {e}")
        dim = 768
        return faiss.IndexFlatIP(dim)


def extract_key_phrases(text, nlp, top_k=5):
    """Extract key noun phrases from text."""
    try:
        doc = nlp(text)
        noun_chunks = [
            chunk.text.lower()
            for chunk in doc.noun_chunks
            if len(chunk.text.split()) > 1 and len(chunk.text) > 5
        ]
        counts = Counter(noun_chunks).most_common(top_k)
        return [phrase for phrase, _ in counts]
    except Exception:
        words = text.split()
        return [' '.join(words[i:i+2]) for i in range(0, min(len(words), top_k*3), 2)][:top_k]


# ============================================================
# TIER DETECTION & CLASSIFICATION
# ============================================================

# Publication type keywords
PUBLICATION_TYPE_KEYWORDS = {
    "Transactions": ["transactions", "trans."],
    "Letters": ["letters", "letter"],
    "Review": ["review", "reviews"],
    "Conference": ["conference", "proceedings", "symposium", "workshop"],
    "Magazine": ["magazine"],
}

# High-prestige journal name patterns (partial matching)
PRESTIGE_PATTERNS = {
    "A*": ["nature", "science", "cell", "lancet", "nejm", "jama", "ieee transactions", 
           "acm transactions", "physical review letters"],
    "A": ["ieee", "acm", "springer", "elsevier", "wiley", "oxford", "cambridge",
          "proceedings of the", "journal of the"],
}


def detect_publication_type(display_name: str) -> str:
    """
    Detect publication type from display name keywords.
    Returns: "Transactions" | "Letters" | "Review" | "Conference" | "Magazine" | "Journal"
    """
    name_lower = display_name.lower()
    for pub_type, keywords in PUBLICATION_TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in name_lower:
                return pub_type
    return "Journal"


def determine_tier(journal_data: dict) -> dict:
    """
    Classify journal into quality tier using heuristics from OpenAlex data.
    
    Tiers:
    - A*/Q1: Top-tier venues (Nature, Science, IEEE Trans, etc.)
    - A/Q2: High-quality venues (major publishers, high concept scores)
    - B/Q3: Mid-tier venues
    - C/Q4: Emerging/niche venues
    
    Returns: {tier: str, tier_score: float (0-1), tier_label: str}
    """
    display_name = journal_data.get("display_name", "").lower()
    x_concepts = journal_data.get("x_concepts", [])
    works_count = journal_data.get("works_count", 0)
    cited_by_count = journal_data.get("cited_by_count", 0)
    
    # Calculate base score from OpenAlex metrics
    # Normalize works_count (assume max ~500k for top journals)
    works_score = min(works_count / 100000, 1.0) if works_count else 0
    # Normalize citations (assume max ~10M for top journals)
    citation_score = min(cited_by_count / 1000000, 1.0) if cited_by_count else 0
    # Concept relevance score (average of top concept scores)
    concept_scores = [c.get("score", 0) for c in x_concepts[:5]] if x_concepts else [0]
    concept_avg = sum(concept_scores) / len(concept_scores) if concept_scores else 0
    
    # Base tier score
    base_score = (works_score * 0.3) + (citation_score * 0.4) + (concept_avg * 0.3)
    
    # Prestige boost from name patterns
    prestige_boost = 0
    for tier, patterns in PRESTIGE_PATTERNS.items():
        for pattern in patterns:
            if pattern in display_name:
                prestige_boost = 0.4 if tier == "A*" else 0.2
                break
        if prestige_boost:
            break
    
    tier_score = min(base_score + prestige_boost, 1.0)
    
    # Classify into tiers
    if tier_score >= 0.7:
        tier, tier_label = "A*/Q1", "Top-Tier"
    elif tier_score >= 0.45:
        tier, tier_label = "A/Q2", "High-Quality"
    elif tier_score >= 0.25:
        tier, tier_label = "B/Q3", "Mid-Tier"
    else:
        tier, tier_label = "C/Q4", "Emerging"
    
    return {
        "tier": tier,
        "tier_score": round(tier_score, 3),
        "tier_label": tier_label,
    }


def get_indexing_info(journal_data: dict) -> list:
    """Infer likely indexing from journal metadata."""
    tier_info = determine_tier(journal_data)
    tier_score = tier_info["tier_score"]
    
    indexing = []
    if tier_score >= 0.6:
        indexing.extend(["Scopus", "Web of Science"])
    elif tier_score >= 0.4:
        indexing.append("Scopus")
    
    if tier_score >= 0.3:
        indexing.append("Google Scholar")
    
    # Check for Indian journals
    display_name = journal_data.get("display_name", "").lower()
    if "indian" in display_name or "india" in display_name:
        if tier_score >= 0.3:
            indexing.append("UGC CARE")
    
    return indexing if indexing else ["Google Scholar"]


# Ambition mode weight configurations
AMBITION_WEIGHTS = {
    "conservative": {"similarity": 0.8, "tier": 0.2},
    "balanced": {"similarity": 0.6, "tier": 0.4},
    "ambitious": {"similarity": 0.4, "tier": 0.6},
}


def calculate_weighted_score(
    similarity: float, 
    tier_score: float,
    ambition: str = "balanced"
) -> float:
    """
    Calculate weighted score combining semantic similarity and tier quality.
    
    Args:
        similarity: FAISS cosine similarity (0-1 range)
        tier_score: Journal tier score (0-1 range)
        ambition: "conservative" | "balanced" | "ambitious"
    
    Returns:
        Weighted score (0-1 range)
    """
    weights = AMBITION_WEIGHTS.get(ambition, AMBITION_WEIGHTS["balanced"])
    return round(
        weights["similarity"] * similarity + weights["tier"] * tier_score, 
        4
    )


def determine_strategic_fit(
    similarity: float, 
    tier_score: float, 
    rank_in_results: int,
    total_results: int
) -> str:
    """
    Label recommendation as Reach, Target, or Safety.
    
    - Reach: High tier, potentially lower similarity (stretch goal)
    - Target: Good balance of tier and similarity
    - Safety: High similarity, any tier (likely acceptance)
    """
    # Top third by tier but lower similarity = Reach
    if tier_score >= 0.6 and similarity < 0.7:
        return "Reach"
    # High similarity = Safety
    elif similarity >= 0.75:
        return "Safety"
    # Everything else = Target
    else:
        return "Target"


def recommend_journals(
    query: str, 
    journals: list, 
    index, 
    model, 
    domains_filter: list = None, 
    top_k: int = 10,
    ambition: str = "balanced"
) -> tuple:
    """
    Recommend journals based on query embedding with tier classification.
    
    Args:
        query: Combined title + abstract text
        journals: List of journal metadata from OpenAlex
        index: FAISS index
        model: SentenceTransformer model
        domains_filter: Optional list of domain names to filter by
        top_k: Number of recommendations to return
        ambition: "conservative" | "balanced" | "ambitious"
    
    Returns:
        Tuple of (recommendations list, warnings list)
    """
    _lazy_imports()
    warnings = []
    
    if not journals or index.ntotal == 0:
        return [], ["No journals available"]

    # Abstract length warning
    word_count = len(query.split())
    if word_count < 50:
        warnings.append("Abstract is short (<50 words). Transactions/Letters recommendations may be less accurate.")

    try:
        q_emb = model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, ids = index.search(q_emb, min(top_k * 4, index.ntotal))
        recs = []

        for score, idx in zip(scores[0], ids[0]):
            if idx >= len(journals):
                continue

            j = journals[idx]
            j_domains = get_journal_domains(j)
            if domains_filter and not set(domains_filter) & set(j_domains):
                continue

            # Tier detection
            tier_info = determine_tier(j)
            pub_type = detect_publication_type(j.get("display_name", ""))
            indexing = get_indexing_info(j)
            
            # Calculate weighted score with ambition mode
            similarity = float(score)
            weighted_score = calculate_weighted_score(
                similarity, 
                tier_info["tier_score"],
                ambition
            )

            home = j.get("homepage_url") or j.get("id")
            
            recs.append({
                "title": j["display_name"],
                "abbr": j.get("abbreviated_title", ""),
                "publisher": j.get("host_organization_name", "N/A"),
                "issn": j.get("issn_l", "N/A"),
                "url": home,
                "domains": j_domains,
                # Scores
                "similarity_score": round(similarity, 4),
                "tier_score": tier_info["tier_score"],
                "weighted_score": weighted_score,
                # Classification
                "tier": tier_info["tier"],
                "tier_label": tier_info["tier_label"],
                "publication_type": pub_type,
                "indexing": indexing,
                # Placeholder for strategic fit (assigned after sorting)
                "strategic_fit": None,
            })
            
            if len(recs) >= top_k * 3:  # Fetch extra for filtering/mixing
                break

        # Sort by weighted score (descending)
        recs.sort(key=lambda x: x["weighted_score"], reverse=True)
        
        # Assign strategic fit labels
        for i, rec in enumerate(recs[:top_k]):
            rec["strategic_fit"] = determine_strategic_fit(
                rec["similarity_score"],
                rec["tier_score"],
                i,
                min(len(recs), top_k)
            )
        
        # Ensure mix of strategic fits if possible
        final_recs = recs[:top_k]
        
        return final_recs, warnings

    except Exception as e:
        print(f"Error recommending journals: {e}")
        return [], [f"Recommendation error: {str(e)}"]


# ============================================================
# INITIALIZATION
# ============================================================

def initialize_backend(force_refresh: bool = False):
    """Initialize models and data in background thread with SQLite & FAISS disk caching."""
    global _state
    try:
        print("Initializing backend...")

        print("Loading spaCy model...")
        _state["nlp"] = load_spacy_model()

        print("Loading embedding model...")
        _state["embedder"] = load_embedder()

        db_manager.init_db()

        loaded_from_db = False
        if not force_refresh and db_manager.is_cache_valid():
            try:
                print("Loading cached journal metadata and FAISS index from SQLite & disk (Offline mode)...")
                _state["journals"] = db_manager.load_all_journals()
                _lazy_imports()
                _state["index"] = db_manager.load_faiss_index()
                loaded_from_db = True
                print(f"Loaded {len(_state['journals'])} cached journals and FAISS index from SQLite & disk in offline mode!")
            except Exception as e:
                print(f"Notice: Failed to load from database ({e}), fetching fresh data...")

        if not loaded_from_db:
            print("Fetching journals from OpenAlex...")
            _state["journals"] = fetch_openalex_journals()

            print("Building FAISS index...")
            _state["index"] = build_faiss_index(_state["journals"], _state["embedder"])

            print("Saving journals and FAISS index to SQLite database and disk...")
            try:
                db_manager.save_journals_and_index(
                    _state["journals"],
                    _state["index"],
                    tier_func=determine_tier,
                    pub_type_func=detect_publication_type,
                    indexing_func=get_indexing_info,
                    domains_func=get_journal_domains,
                )
                print("Database and FAISS index saved successfully!")
            except Exception as se:
                print(f"Notice: Failed to save to database: {se}")

        print("Extracting domains...")
        _state["domains"] = extract_journal_domains(_state["journals"])

        _state["init_complete"] = True
        print("Backend initialization complete!")

    except Exception as e:
        _state["init_error"] = str(e)
        print(f"Backend initialization failed: {e}")


def ensure_backend_initialized():
    """Ensure models and journal cache are loaded into memory."""
    if _state["init_complete"]:
        return True
    with _lock:
        if _state["init_complete"]:
            return True
        initialize_backend()
        return _state["init_complete"]


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def index():
    """Render main page."""
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Check initialization status and database health."""
    cache_status = db_manager.get_cache_status()
    return jsonify({
        "init_complete": _state["init_complete"],
        "init_error": _state["init_error"],
        "journal_count": len(_state["journals"]) if _state["journals"] else 0,
        "domains": _state["domains"],
        "database": cache_status,
        "syncing": _state["syncing"],
    })


@app.route("/api/database/status")
def api_database_status():
    """Get offline database and sync status."""
    cache_status = db_manager.get_cache_status()
    cache_status["syncing"] = _state["syncing"]
    return jsonify(cache_status)


@app.route("/api/database/sync", methods=["POST"])
def api_database_sync():
    """Trigger manual on-demand re-sync with OpenAlex in background."""
    if _state["syncing"]:
        return jsonify({"status": "already_syncing", "message": "Synchronization is already in progress."}), 409

    def _sync_worker():
        global _state
        _state["syncing"] = True
        try:
            initialize_backend(force_refresh=True)
        finally:
            _state["syncing"] = False

    sync_thread = threading.Thread(target=_sync_worker, daemon=True)
    sync_thread.start()
    return jsonify({"status": "sync_started", "message": "Database synchronization started in background."})


@app.route("/api/database/settings", methods=["POST"])
def api_database_settings():
    """Update cache TTL interval days and auto-sync setting."""
    data = request.get_json() or {}
    interval_days = data.get("interval_days")
    auto_sync = data.get("auto_sync")
    status = db_manager.update_sync_settings(interval_days=interval_days, auto_sync=auto_sync)
    return jsonify(status)


@app.route("/api/rate-paper", methods=["POST"])
def api_rate_paper():
    """Evaluate manuscript across standardized ICML dimensions."""
    data = request.get_json() or {}
    title = data.get("title", "").strip()
    abstract = data.get("abstract", "").strip()
    full_text = data.get("full_text", "").strip()

    if not title and not abstract:
        return jsonify({"error": "Either paper title or abstract is required for evaluation."}), 400

    try:
        report = icml_evaluator.evaluate_paper(title, abstract, full_text)
        eval_id = db_manager.save_paper_evaluation(report)
        report["id"] = eval_id
        return jsonify(report)
    except Exception as e:
        return jsonify({"error": f"Evaluation failed: {str(e)}"}), 500


@app.route("/api/evaluations/history")
def api_evaluations_history():
    """Get history of past ICML evaluations from SQLite."""
    limit = request.args.get("limit", 20, type=int)
    history = db_manager.get_paper_evaluations(limit=limit)
    return jsonify({"history": history, "total": len(history)})


@app.route("/api/keywords/wordcloud", methods=["POST"])
def api_keywords_wordcloud():
    """Generate hybrid YAKE + TF-IDF + Embedding keywords for interactive word cloud."""
    if not _state["init_complete"] and not _state.get("embedder"):
        ensure_backend_initialized()

    data = request.get_json(silent=True) or {}
    title = data.get("title", "").strip()
    abstract = data.get("abstract", "").strip()
    text = data.get("text", "").strip()

    if not abstract and text:
        abstract = text

    if not title and not abstract:
        return jsonify({"error": "Please provide paper title, abstract, or text for keyword extraction."}), 400

    top_k = min(50, max(5, int(data.get("top_k", 30))))

    keywords = keyword_extractor.extract_hybrid_keywords(
        title,
        abstract,
        embedder=_state.get("embedder"),
        top_k=top_k
    )
    return jsonify({"keywords": keywords, "total": len(keywords)})


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    """Get journal recommendations."""
    if not _state["init_complete"]:
        ensure_backend_initialized()

    if not _state["init_complete"]:
        return jsonify({"error": f"Backend initialization error: {_state.get('init_error', 'Please wait.')}"}), 503

    data = request.get_json(silent=True) or {}
    title = data.get("title", "").strip()
    abstract = data.get("abstract", "").strip()
    text = data.get("text", "").strip()

    if not abstract and text:
        abstract = text

    if not title and not abstract:
        return jsonify({"error": "Please provide paper title or abstract for recommendations."}), 400

    if not title:
        title = "Manuscript"
    if not abstract:
        abstract = title

    query = f"{title} {abstract}".strip()

    # Extract key topics
    topics = extract_key_phrases(query, _state["nlp"])

    # Get filters and settings
    domains_filter = data.get("domains", [])
    tier_min = float(data.get("tier_min", 0.0) or 0.0)  # Minimum tier score filter
    indexing_filter = data.get("indexing", [])
    top_k = min(50, max(1, int(data.get("top_k", 5))))
    ambition = data.get("ambition", "balanced")  # conservative | balanced | ambitious
    
    # Validate ambition mode
    if ambition not in ["conservative", "balanced", "ambitious"]:
        ambition = "balanced"

    # Get recommendations with tier classification
    recs, warnings = recommend_journals(
        query,
        _state["journals"],
        _state["index"],
        _state["embedder"],
        domains_filter if domains_filter else None,
        top_k=top_k * 2,  # Fetch extra for post-filtering
        ambition=ambition
    )

    # Apply filters
    filtered_recs = []
    for r in recs:
        # Filter by minimum tier score
        if tier_min and r["tier_score"] < tier_min:
            continue
        # Filter by required indexing
        if indexing_filter and not set(indexing_filter).issubset(set(r.get("indexing", []))):
            continue
        filtered_recs.append(r)
        if len(filtered_recs) >= top_k:
            break

    # If filters were too strict and left no results, show top unfiltered recs with note
    if not filtered_recs and recs:
        filtered_recs = recs[:top_k]
        warnings.append("Broadened filters to display nearest matching venues.")

    return jsonify({
        "topics": topics,
        "recommendations": filtered_recs,
        "total_found": len(filtered_recs),
        "ambition_mode": ambition,
        "warnings": warnings,
    })


# ============================================================
# PHASE 2: INTEGRATED PROOFREADING SUITE API ENDPOINTS
# ============================================================

@app.route("/api/proofread", methods=["POST"])
def api_proofread():
    """Run sentence-level federated proofreading on submitted text."""
    if proofreading_module is None:
        return jsonify({"error": "Proofreading module is not available."}), 503

    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please provide text in the request body."}), 400

    sentences = split_sentences(text)
    grounding = None
    try:
        from paper_grounding import build_text_grounding
        grounding = build_text_grounding(sentences)
        results = proofreading_module.analyze_sentences(sentences, grounding_context=grounding)
    except Exception:
        results = proofreading_module.analyze_sentences(sentences)

    resp = {
        "summary": proofreading_module.summarize(results),
        "results": results
    }
    if grounding and hasattr(grounding, "to_dict"):
        resp["grounding"] = grounding.to_dict()
    return jsonify(resp)


@app.route("/api/proofread/pdf", methods=["POST"])
def api_proofread_pdf():
    """Extract and proofread digital academic manuscripts uploaded as PDF."""
    if proofreading_module is None or ingest_pdf is None:
        return jsonify({"error": "PDF proofreading pipeline is not available."}), 503

    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"error": "Please upload a PDF file in the 'file' field."}), 400
    if not upload.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only .pdf files are supported."}), 400

    try:
        document = ingest_pdf(upload.read())
    except PDFIngestionError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        return jsonify({"error": f"Failed to ingest PDF: {exc}"}), 500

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
    grounding = None
    try:
        from paper_grounding import build_document_grounding_from_sections
        grounding, _ = build_document_grounding_from_sections(raw_sections, title=document.title)
    except Exception:
        pass

    sections, all_results = [], []
    current_flat_idx = 0
    for section in document.sections:
        sentences = section.sentences()
        sec_texts = [s.text for s in sentences]
        if section.proofread:
            try:
                results = proofreading_module.analyze_sentences(sec_texts, grounding_context=grounding, start_idx=current_flat_idx)
            except TypeError:
                results = proofreading_module.analyze_sentences(sec_texts)
        else:
            results = [
                {"sentence": s.text, "verdict": "skipped", "confidence": None, "note": None, "attributions": [], "reasoning": None}
                for s in sentences
            ]
        for result, sentence in zip(results, sentences):
            result["page"] = sentence.page
        all_results.extend(r for r in results if r["verdict"] != "skipped")
        sections.append({
            "heading": section.heading,
            "page": section.page,
            "level": section.level,
            "proofread": section.proofread,
            "results": results
        })
        current_flat_idx += len(sentences)

    summary = proofreading_module.summarize(all_results)
    summary["sections"] = len(sections)
    resp = {
        "document": {
            "filename": upload.filename,
            "title": document.title,
            "page_count": document.page_count,
            "warnings": document.warnings,
        },
        "summary": summary,
        "sections": sections,
    }
    if grounding and hasattr(grounding, "to_dict"):
        resp["grounding"] = grounding.to_dict()
    return jsonify(resp)


@app.route("/api/proofread/rewrite", methods=["POST"])
def api_proofread_rewrite():
    """Rewrite a sentence with academic grounding and verification."""
    if proofreading_module is None or not hasattr(proofreading_module, "api_proofread_rewrite"):
        return jsonify({"error": "Proofreading rewrite module is not available."}), 503
    return proofreading_module.api_proofread_rewrite()


@app.route("/api/proofread/explain-shap", methods=["POST"])
def api_proofread_explain_shap():
    """Deep SHAP explainability for single-sentence attribution."""
    if proofreading_module is None:
        return jsonify({"error": "Proofreading module is not available."}), 503

    payload = request.get_json(silent=True) or {}
    sentence = payload.get("sentence", "").strip()
    if not sentence:
        return jsonify({"error": "Please provide 'sentence' in request body."}), 400

    tokenizer, model, device = proofreading_module.get_model()
    if model is None:
        return jsonify({"error": "Federated DistilBERT model is not loaded."}), 503

    try:
        from reasoning import explain_with_shap
        shap_result = explain_with_shap(sentence, model, tokenizer, device)
        return jsonify(shap_result)
    except Exception as exc:
        return jsonify({"error": f"SHAP calculation error: {exc}"}), 500


@app.route("/api/proofread/status", methods=["GET"])
def api_proofread_status():
    """Check status of federated proofreading model."""
    if proofreading_module is None:
        return jsonify({"available": False, "model_loaded": False, "device": "none"})
    tok, model, dev = proofreading_module.get_model()
    return jsonify({
        "available": True,
        "model_loaded": model is not None,
        "device": str(dev) if dev else "cpu"
    })


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5020))
    # If reloader is enabled, only run background thread in the active worker process
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
        init_thread = threading.Thread(target=initialize_backend, daemon=True)
        init_thread.start()

    # Run Flask app with auto-reloader enabled
    app.run(debug=True, host="0.0.0.0", port=port, use_reloader=True)
