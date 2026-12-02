"""
Two-layer SQLite cache — the answer to "data fast when already asked".

Layers:
1. Report cache (24h TTL): keyed by normalized topic + max_sources. A repeat
   request returns in milliseconds instead of a ~22s cold run — and costs
   zero LLM/embedding quota, which on the free tier is the binding constraint.
2. Scrape cache (7d TTL): keyed by normalized URL, stores extracted text+title.
   Even on report-cache miss, overlapping sources across related topics skip
   re-fetching AND re-extraction — the slowest network part of the pipeline.

Design honesty:
- On Render's free tier the filesystem wipes on spin-down, so cache value is
  per-awake-window there. On a persistent machine (the demo laptop) it's fully
  durable. The code neither knows nor cares — it just works in both.
- Every cache failure degrades to a miss. The cache must never be the reason
  a research run fails.
"""
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time

from config import settings

logger = logging.getLogger("research-agent")

REPORT_TTL_SECONDS = 24 * 3600
SCRAPE_TTL_SECONDS = 7 * 24 * 3600

_lock = threading.Lock()
_conn = None


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        path = os.path.normpath(settings.CACHE_DB_PATH)
        _conn = sqlite3.connect(path, check_same_thread=False)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute(
            "CREATE TABLE IF NOT EXISTS report_cache ("
            "  key TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        _conn.execute(
            "CREATE TABLE IF NOT EXISTS scrape_cache ("
            "  key TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at REAL NOT NULL)"
        )
    return _conn


def _report_key(topic: str, max_sources: int) -> str:
    normalized = " ".join(topic.lower().split())
    return hashlib.sha256(f"{normalized}|{max_sources}".encode()).hexdigest()


def _scrape_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()


def get_cached_report(topic: str, max_sources: int) -> dict | None:
    try:
        with _lock:
            row = _get_conn().execute(
                "SELECT payload, created_at FROM report_cache WHERE key = ?",
                (_report_key(topic, max_sources),),
            ).fetchone()
        if not row:
            return None
        payload, created_at = row
        if time.time() - created_at > REPORT_TTL_SECONDS:
            return None
        logger.info("report cache HIT for topic %r", topic)
        return json.loads(payload)
    except Exception as exc:
        logger.info("report cache read failed (treated as miss): %s", exc)
        return None


def store_report(topic: str, max_sources: int, report: dict) -> None:
    try:
        with _lock:
            _get_conn().execute(
                "INSERT OR REPLACE INTO report_cache (key, payload, created_at) VALUES (?, ?, ?)",
                (_report_key(topic, max_sources), json.dumps(report), time.time()),
            )
            _get_conn().commit()
    except Exception as exc:
        logger.info("report cache write failed (ignored): %s", exc)


def get_cached_scrape(url: str) -> dict | None:
    """Returns {text, title} or None."""
    try:
        with _lock:
            row = _get_conn().execute(
                "SELECT payload, created_at FROM scrape_cache WHERE key = ?",
                (_scrape_key(url),),
            ).fetchone()
        if not row:
            return None
        payload, created_at = row
        if time.time() - created_at > SCRAPE_TTL_SECONDS:
            return None
        return json.loads(payload)
    except Exception:
        return None


def store_scrape(url: str, text: str, title: str) -> None:
    try:
        with _lock:
            _get_conn().execute(
                "INSERT OR REPLACE INTO scrape_cache (key, payload, created_at) VALUES (?, ?, ?)",
                (_scrape_key(url), json.dumps({"text": text, "title": title}), time.time()),
            )
            _get_conn().commit()
    except Exception:
        pass
