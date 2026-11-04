"""
Database & Cache Manager for LucidPaper Journal Recommender
Provides SQLite metadata persistence, FAISS vector index serialization,
configurable TTL caching, and paper evaluation storage.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone

# Lazy faiss import
faiss = None

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEFAULT_DB_PATH = os.path.join(DEFAULT_DATA_DIR, "lucidpaper.db")
DEFAULT_INDEX_PATH = os.path.join(DEFAULT_DATA_DIR, "journals.index")


def _get_faiss():
    global faiss
    if faiss is None:
        import faiss as _faiss
        faiss = _faiss
    return faiss


def get_db_connection(db_path: str = None) -> sqlite3.Connection:
    """Create and return a SQLite database connection with row factory."""
    path = db_path or DEFAULT_DB_PATH
    dir_name = os.path.dirname(os.path.abspath(path))
    if dir_name and not os.path.exists(dir_name):
        try:
            os.makedirs(dir_name, exist_ok=True)
        except Exception:
            pass
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = None):
    """Initialize database tables and default metadata row."""
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()

            # 1. Journals Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS journals (
                    id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    abbreviated_title TEXT,
                    host_organization_name TEXT,
                    issn_l TEXT,
                    homepage_url TEXT,
                    works_count INTEGER DEFAULT 0,
                    cited_by_count INTEGER DEFAULT 0,
                    description TEXT DEFAULT '',
                    domains_json TEXT DEFAULT '[]',
                    raw_json TEXT DEFAULT '{}',
                    tier TEXT,
                    tier_score REAL DEFAULT 0.0,
                    tier_label TEXT,
                    publication_type TEXT,
                    indexing_json TEXT DEFAULT '[]',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_journals_tier ON journals(tier);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_journals_pubtype ON journals(publication_type);")

            # 2. Cache Metadata Table (Singleton id=1)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cache_metadata (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_synced_at TEXT,
                    sync_interval_days INTEGER DEFAULT 30,
                    auto_sync_enabled INTEGER DEFAULT 1,
                    total_journals_indexed INTEGER DEFAULT 0
                );
            """)
            cursor.execute("""
                INSERT OR IGNORE INTO cache_metadata (id, last_synced_at, sync_interval_days, auto_sync_enabled, total_journals_indexed)
                VALUES (1, NULL, 30, 1, 0);
            """)

            # 3. Paper Evaluations Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS paper_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    confidence INTEGER NOT NULL,
                    dimensions_json TEXT NOT NULL,
                    strengths_json TEXT NOT NULL,
                    weaknesses_json TEXT NOT NULL,
                    checklist_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.commit()
    except sqlite3.OperationalError:
        # Schema already initialized or database is read-only; allow read operations to continue
        pass
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_eval_created ON paper_evaluations(created_at DESC);")
        conn.commit()


def is_cache_valid(db_path: str = None, index_path: str = None, default_interval_days: int = 30) -> bool:
    """
    Check if the local SQLite database and FAISS index are present, non-empty,
    and within the configured sync TTL (default 30 days).
    """
    db_file = db_path or DEFAULT_DB_PATH
    idx_file = index_path or DEFAULT_INDEX_PATH

    if not os.path.exists(db_file) or not os.path.exists(idx_file):
        return False

    try:
        with get_db_connection(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM journals")
            count = cursor.fetchone()[0]
            if count == 0:
                return False

            cursor.execute("SELECT last_synced_at, sync_interval_days FROM cache_metadata WHERE id = 1")
            row = cursor.fetchone()
            if not row or not row["last_synced_at"]:
                return False

            interval_days = row["sync_interval_days"] if row["sync_interval_days"] is not None else default_interval_days
            # Manual / strict offline mode: interval 0 means never expire
            if interval_days == 0:
                return True

            last_synced = datetime.fromisoformat(row["last_synced_at"])
            if last_synced.tzinfo is None:
                last_synced = last_synced.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)

            delta = (now - last_synced).total_seconds() / 86400.0
            return delta < interval_days
    except Exception as e:
        print(f"Error checking cache validity: {e}")
        return False


def get_cache_status(db_path: str = None, index_path: str = None) -> dict:
    """Return comprehensive metadata about database health and sync status."""
    db_file = db_path or DEFAULT_DB_PATH
    idx_file = index_path or DEFAULT_INDEX_PATH
    init_db(db_file)

    status = {
        "db_exists": os.path.exists(db_file),
        "index_exists": os.path.exists(idx_file),
        "is_valid": False,
        "journal_count": 0,
        "last_synced_at": None,
        "sync_interval_days": 30,
        "auto_sync_enabled": True,
        "days_since_sync": None,
        "days_until_sync": None,
    }

    try:
        with get_db_connection(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM journals")
            status["journal_count"] = cursor.fetchone()[0]

            cursor.execute("""
                SELECT last_synced_at, sync_interval_days, auto_sync_enabled, total_journals_indexed 
                FROM cache_metadata WHERE id = 1
            """)
            row = cursor.fetchone()
            if row:
                status["last_synced_at"] = row["last_synced_at"]
                status["sync_interval_days"] = row["sync_interval_days"]
                status["auto_sync_enabled"] = bool(row["auto_sync_enabled"])

                if row["last_synced_at"]:
                    last_synced = datetime.fromisoformat(row["last_synced_at"])
                    if last_synced.tzinfo is None:
                        last_synced = last_synced.replace(tzinfo=timezone.utc)
                    now = datetime.now(timezone.utc)
                    days_passed = round((now - last_synced).total_seconds() / 86400.0, 1)
                    status["days_since_sync"] = max(0.0, days_passed)
                    if row["sync_interval_days"] == 0:
                        status["days_until_sync"] = "Offline / Manual Only"
                    else:
                        status["days_until_sync"] = max(0.0, round(row["sync_interval_days"] - days_passed, 1))

        status["is_valid"] = is_cache_valid(db_file, idx_file)
    except Exception as e:
        status["error"] = str(e)

    return status


def update_sync_settings(interval_days: int = None, auto_sync: bool = None, db_path: str = None) -> dict:
    """Update cache TTL interval and auto-sync flag."""
    db_file = db_path or DEFAULT_DB_PATH
    init_db(db_file)
    try:
        with get_db_connection(db_file) as conn:
            cursor = conn.cursor()
            if interval_days is not None and auto_sync is not None:
                cursor.execute("""
                    UPDATE cache_metadata 
                    SET sync_interval_days = ?, auto_sync_enabled = ?
                    WHERE id = 1
                """, (int(interval_days), 1 if auto_sync else 0))
            elif interval_days is not None:
                cursor.execute("UPDATE cache_metadata SET sync_interval_days = ? WHERE id = 1", (int(interval_days),))
            elif auto_sync is not None:
                cursor.execute("UPDATE cache_metadata SET auto_sync_enabled = ? WHERE id = 1", (1 if auto_sync else 0,))
            conn.commit()
    except sqlite3.OperationalError:
        pass
    return get_cache_status(db_file)


def save_faiss_index(index, index_path: str = None):
    """Serialize FAISS vector index to disk."""
    _faiss = _get_faiss()
    idx_file = index_path or DEFAULT_INDEX_PATH
    dir_name = os.path.dirname(os.path.abspath(idx_file))
    if dir_name and not os.path.exists(dir_name):
        try:
            os.makedirs(dir_name, exist_ok=True)
        except Exception:
            pass
    _faiss.write_index(index, idx_file)


def load_faiss_index(index_path: str = None):
    """Deserialize FAISS vector index from disk."""
    _faiss = _get_faiss()
    idx_file = index_path or DEFAULT_INDEX_PATH
    if not os.path.exists(idx_file):
        raise FileNotFoundError(f"FAISS index file not found at {idx_file}")
    return _faiss.read_index(idx_file)


def save_journals_and_index(
    journals: list,
    index,
    db_path: str = None,
    index_path: str = None,
    tier_func=None,
    pub_type_func=None,
    indexing_func=None,
    domains_func=None,
):
    """
    Bulk upsert journals into SQLite and write FAISS index to disk.
    Updates cache_metadata with current timestamp.
    """
    db_file = db_path or DEFAULT_DB_PATH
    idx_file = index_path or DEFAULT_INDEX_PATH
    init_db(db_file)

    # 1. Save FAISS index
    if index is not None:
        save_faiss_index(index, idx_file)

    # 2. Upsert journals into SQLite
    with get_db_connection(db_file) as conn:
        cursor = conn.cursor()
        now_iso = datetime.now(timezone.utc).isoformat()

        records = []
        for j in journals:
            j_id = j.get("id") or j.get("display_name")
            display_name = j.get("display_name", "")
            abbr = j.get("abbreviated_title", "")
            publisher = j.get("host_organization_name", "N/A")
            issn = j.get("issn_l", "N/A")
            url = j.get("homepage_url") or j.get("id", "")
            works = j.get("works_count", 0) or 0
            cited = j.get("cited_by_count", 0) or 0
            desc = j.get("description", "") or ""

            # Compute tier & classification if helper functions provided
            tier_info = tier_func(j) if tier_func else {"tier": "B/Q3", "tier_score": 0.3, "tier_label": "Mid-Tier"}
            pub_type = pub_type_func(display_name) if pub_type_func else "Journal"
            indexing = indexing_func(j) if indexing_func else ["Google Scholar"]
            domains = domains_func(j) if domains_func else []

            records.append((
                j_id,
                display_name,
                abbr,
                publisher,
                issn,
                url,
                works,
                cited,
                desc,
                json.dumps(domains),
                json.dumps(j),
                tier_info.get("tier", "B/Q3"),
                tier_info.get("tier_score", 0.3),
                tier_info.get("tier_label", "Mid-Tier"),
                pub_type,
                json.dumps(indexing),
                now_iso
            ))

        cursor.executemany("""
            INSERT INTO journals (
                id, display_name, abbreviated_title, host_organization_name,
                issn_l, homepage_url, works_count, cited_by_count, description,
                domains_json, raw_json, tier, tier_score, tier_label,
                publication_type, indexing_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                display_name=excluded.display_name,
                abbreviated_title=excluded.abbreviated_title,
                host_organization_name=excluded.host_organization_name,
                issn_l=excluded.issn_l,
                homepage_url=excluded.homepage_url,
                works_count=excluded.works_count,
                cited_by_count=excluded.cited_by_count,
                description=excluded.description,
                domains_json=excluded.domains_json,
                raw_json=excluded.raw_json,
                tier=excluded.tier,
                tier_score=excluded.tier_score,
                tier_label=excluded.tier_label,
                publication_type=excluded.publication_type,
                indexing_json=excluded.indexing_json,
                updated_at=excluded.updated_at;
        """, records)

        # Update cache metadata
        cursor.execute("""
            UPDATE cache_metadata 
            SET last_synced_at = ?, total_journals_indexed = ?
            WHERE id = 1
        """, (now_iso, len(journals)))

        conn.commit()


def load_all_journals(db_path: str = None) -> list:
    """
    Load all journals from SQLite in milliseconds, reconstructing dictionary format
    expected by the recommendation engine.
    """
    db_file = db_path or DEFAULT_DB_PATH
    init_db(db_file)

    journals = []
    with get_db_connection(db_file) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, display_name, abbreviated_title, host_organization_name,
                   issn_l, homepage_url, works_count, cited_by_count, description,
                   domains_json, raw_json, tier, tier_score, tier_label,
                   publication_type, indexing_json
            FROM journals
            ORDER BY display_name ASC
        """)
        rows = cursor.fetchall()
        for r in rows:
            raw = {}
            if r["raw_json"]:
                try:
                    raw = json.loads(r["raw_json"])
                except Exception:
                    raw = {}

            # Augment with curated column fields
            raw["id"] = r["id"]
            raw["display_name"] = r["display_name"]
            raw["abbreviated_title"] = r["abbreviated_title"] or ""
            raw["host_organization_name"] = r["host_organization_name"] or "N/A"
            raw["issn_l"] = r["issn_l"] or "N/A"
            raw["homepage_url"] = r["homepage_url"] or ""
            raw["works_count"] = r["works_count"]
            raw["cited_by_count"] = r["cited_by_count"]
            raw["description"] = r["description"] or ""

            # Decoded pre-computed properties
            try:
                raw["domains"] = json.loads(r["domains_json"]) if r["domains_json"] else []
            except Exception:
                raw["domains"] = []

            try:
                raw["indexing"] = json.loads(r["indexing_json"]) if r["indexing_json"] else []
            except Exception:
                raw["indexing"] = []

            raw["tier"] = r["tier"]
            raw["tier_score"] = r["tier_score"]
            raw["tier_label"] = r["tier_label"]
            raw["publication_type"] = r["publication_type"]

            journals.append(raw)

    return journals


_in_memory_evaluations = []


def save_paper_evaluation(eval_data: dict, db_path: str = None) -> int:
    """Save an ICML paper evaluation report to the database or in-memory fallback."""
    db_file = db_path or DEFAULT_DB_PATH
    init_db(db_file)

    try:
        with get_db_connection(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO paper_evaluations (
                    title, abstract, overall_score, decision, confidence,
                    dimensions_json, strengths_json, weaknesses_json, checklist_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                eval_data.get("title", "Untitled Manuscript"),
                eval_data.get("abstract", ""),
                float(eval_data.get("overall_score", 0.0)),
                eval_data.get("decision", "Borderline"),
                int(eval_data.get("confidence", 3)),
                json.dumps(eval_data.get("dimensions", {})),
                json.dumps(eval_data.get("strengths", [])),
                json.dumps(eval_data.get("weaknesses", [])),
                json.dumps(eval_data.get("checklist", []))
            ))
            conn.commit()
            return cursor.lastrowid
    except sqlite3.OperationalError:
        eval_id = len(_in_memory_evaluations) + 1
        record = {
            "id": eval_id,
            "title": eval_data.get("title", "Untitled Manuscript"),
            "abstract": eval_data.get("abstract", "")[:200] + ("..." if len(eval_data.get("abstract", "")) > 200 else ""),
            "overall_score": float(eval_data.get("overall_score", 0.0)),
            "decision": eval_data.get("decision", "Borderline"),
            "confidence": int(eval_data.get("confidence", 3)),
            "dimensions": eval_data.get("dimensions", {}),
            "strengths": eval_data.get("strengths", []),
            "weaknesses": eval_data.get("weaknesses", []),
            "checklist": eval_data.get("checklist", []),
            "created_at": datetime.now(timezone.utc).isoformat()
        }
        _in_memory_evaluations.insert(0, record)
        return eval_id


def get_paper_evaluations(limit: int = 20, db_path: str = None) -> list:
    """Retrieve recent paper evaluation reports ordered by creation date."""
    db_file = db_path or DEFAULT_DB_PATH
    init_db(db_file)

    results = []
    try:
        with get_db_connection(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, title, abstract, overall_score, decision, confidence,
                       dimensions_json, strengths_json, weaknesses_json, checklist_json, created_at
                FROM paper_evaluations
                ORDER BY id DESC
                LIMIT ?
            """, (int(limit),))
            rows = cursor.fetchall()

            for r in rows:
                results.append({
                    "id": r["id"],
                    "title": r["title"],
                    "abstract": r["abstract"][:200] + ("..." if len(r["abstract"]) > 200 else ""),
                    "overall_score": r["overall_score"],
                    "decision": r["decision"],
                    "confidence": r["confidence"],
                    "dimensions": json.loads(r["dimensions_json"]),
                    "strengths": json.loads(r["strengths_json"]),
                    "weaknesses": json.loads(r["weaknesses_json"]),
                    "checklist": json.loads(r["checklist_json"]),
                    "created_at": r["created_at"],
                })
    except Exception:
        pass

    if _in_memory_evaluations:
        seen_ids = {r["id"] for r in results}
        for mem in _in_memory_evaluations:
            if mem["id"] not in seen_ids:
                results.insert(0, mem)

    return results[:limit]
