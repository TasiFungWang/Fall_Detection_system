import sqlite3
from pathlib import Path
SCHEMA="""
CREATE TABLE IF NOT EXISTS fall_events(event_id TEXT PRIMARY KEY, session TEXT NOT NULL, detected_at TEXT NOT NULL, score REAL, posture TEXT, status TEXT NOT NULL, acknowledged_at TEXT, test INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY, event_id TEXT NOT NULL REFERENCES fall_events(event_id), kind TEXT NOT NULL, retry_key TEXT NOT NULL, message TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, next_at REAL NOT NULL DEFAULT 0, error TEXT, UNIQUE(event_id,kind));
CREATE TABLE IF NOT EXISTS posture_history(id INTEGER PRIMARY KEY, recorded_at TEXT, session TEXT, time_sec REAL, posture TEXT, confidence REAL, ai_state TEXT, score REAL, effective_score REAL, UNIQUE(session,time_sec));
CREATE TABLE IF NOT EXISTS system_logs(id INTEGER PRIMARY KEY, recorded_at TEXT, component TEXT, level TEXT, message TEXT);
"""
def connect(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(path,timeout=5)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c
def init(path):
    with connect(path) as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
