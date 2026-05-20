"""
SQLite database for persisting exam conversion results.

Tables:
  sessions  — exam metadata (one row per upload)
  qa_pairs  — individual Q&A rows (FK → sessions)

Uses WAL mode so background writer thread and API reader thread
do not block each other.
"""

import os
import sqlite3
import shutil
from datetime import datetime, timezone
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exam_data.db")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id                 TEXT PRIMARY KEY,
    created_at         TEXT NOT NULL,
    status             TEXT NOT NULL DEFAULT 'processing',
    total_questions    INTEGER DEFAULT 0,
    error_message      TEXT,
    question_filename  TEXT DEFAULT '',
    answer_filename    TEXT DEFAULT '',
    upload_type        TEXT NOT NULL DEFAULT 'separate',
    name               TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS qa_pairs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT NOT NULL,
    display_order  INTEGER NOT NULL,
    question_id    TEXT DEFAULT '',
    question       TEXT NOT NULL,
    options        TEXT DEFAULT '',
    answer         TEXT DEFAULT '',
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_qa_pairs_session ON qa_pairs(session_id);
"""


@contextmanager
def get_db():
    """Yield a sqlite3.Connection with WAL mode, foreign keys, and Row factory.

    Commits on clean exit, rolls back on exception, always closes.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables and indexes if they do not exist. Idempotent."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_db() as conn:
        conn.executescript(_CREATE_SQL)
        # Migration: add question_id if missing
        cols = [r[1] for r in conn.execute("PRAGMA table_info(qa_pairs)").fetchall()]
        if "question_id" not in cols:
            conn.execute("ALTER TABLE qa_pairs ADD COLUMN question_id TEXT DEFAULT ''")
        # Migration: add name if missing
        sess_cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()]
        if "name" not in sess_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN name TEXT DEFAULT ''")


# ── Write helpers ──────────────────────────────────────────────────────────

def create_session(
    session_id: str,
    question_filename: str = "",
    answer_filename: str = "",
    upload_type: str = "separate",
) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO sessions (id, created_at, status, question_filename, answer_filename, upload_type) "
            "VALUES (?, ?, 'processing', ?, ?, ?)",
            (session_id, now, question_filename, answer_filename, upload_type),
        )


def update_session_status(
    session_id: str,
    status: str,
    total_questions: int = 0,
    error_message: str | None = None,
) -> None:
    with get_db() as conn:
        conn.execute(
            "UPDATE sessions SET status=?, total_questions=?, error_message=? "
            "WHERE id=?",
            (status, total_questions, error_message, session_id),
        )


def insert_qa_pairs(session_id: str, qa_pairs: list[dict], start_order: int = 0) -> None:
    """Batch-insert all qa_pairs for a session in a single transaction.

    If start_order is 0 (default), auto-detect the next display_order from existing
    records for this session so new questions are appended after existing ones.
    """
    with get_db() as conn:
        if start_order == 0:
            row = conn.execute(
                "SELECT COALESCE(MAX(display_order), -1) + 1 FROM qa_pairs WHERE session_id=?",
                (session_id,),
            ).fetchone()
            start_order = row[0]

        rows = [
            (session_id, start_order + idx, p.get("question_id", ""), p.get("question", ""), p.get("options", ""), p.get("answer", ""))
            for idx, p in enumerate(qa_pairs)
        ]
        conn.executemany(
            "INSERT INTO qa_pairs (session_id, display_order, question_id, question, options, answer) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )


# ── Read helpers ───────────────────────────────────────────────────────────

def _row_to_dict(row: sqlite3.Row) -> dict:
    return dict(row)


def get_all_sessions() -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, created_at, status, total_questions, question_filename, answer_filename, upload_type, name "
            "FROM sessions ORDER BY created_at DESC"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_session(session_id: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, created_at, status, total_questions, question_filename, answer_filename, upload_type, name "
            "FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_qa_pairs(session_id: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT question, options, answer, display_order, question_id "
            "FROM qa_pairs WHERE session_id=? ORDER BY display_order ASC",
            (session_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_qa_pair(
    session_id: str,
    display_order: int,
    question: str | None = None,
    options: str | None = None,
    answer: str | None = None,
    question_id: str | None = None,
) -> None:
    """Update fields of a single Q&A pair. Only non-None fields are updated."""
    sets = []
    params = []
    if question is not None:
        sets.append("question=?")
        params.append(question)
    if options is not None:
        sets.append("options=?")
        params.append(options)
    if answer is not None:
        sets.append("answer=?")
        params.append(answer)
    if question_id is not None:
        sets.append("question_id=?")
        params.append(question_id)
    if not sets:
        return
    params.extend([session_id, display_order])
    with get_db() as conn:
        conn.execute(
            f"UPDATE qa_pairs SET {', '.join(sets)} WHERE session_id=? AND display_order=?",
            params,
        )


def delete_qa_pair(session_id: str, display_order: int) -> None:
    """Delete a single Q&A pair and renumber display_order for remaining."""
    with get_db() as conn:
        conn.execute(
            "DELETE FROM qa_pairs WHERE session_id=? AND display_order=?",
            (session_id, display_order),
        )
        # Renumber remaining
        _renumber_qa_pairs(conn, session_id)


def insert_qa_pair(
    session_id: str,
    display_order: int,
    question: str,
    answer: str = "",
    options: str = "",
    question_id: str = "",
) -> None:
    """Insert a single Q&A pair at a specific position, shifting later items up."""
    with get_db() as conn:
        # Shift existing items at or after display_order up by 1
        conn.execute(
            "UPDATE qa_pairs SET display_order = display_order + 1 "
            "WHERE session_id = ? AND display_order >= ?",
            (session_id, display_order),
        )
        conn.execute(
            "INSERT INTO qa_pairs (session_id, display_order, question_id, question, options, answer) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, display_order, question_id, question, options, answer),
        )
        # Update total count
        conn.execute(
            "UPDATE sessions SET total_questions = total_questions + 1 WHERE id = ?",
            (session_id,),
        )


def _renumber_qa_pairs(conn: sqlite3.Connection, session_id: str) -> None:
    """Renumber display_order sequentially (0-based) for a session."""
    rows = conn.execute(
        "SELECT id FROM qa_pairs WHERE session_id=? ORDER BY display_order ASC",
        (session_id,),
    ).fetchall()
    for new_idx, row in enumerate(rows):
        conn.execute(
            "UPDATE qa_pairs SET display_order=? WHERE id=?",
            (new_idx, row["id"]),
        )
    conn.execute(
        "UPDATE sessions SET total_questions=? WHERE id=?",
        (len(rows), session_id),
    )


def rename_session(session_id: str, name: str) -> None:
    with get_db() as conn:
        conn.execute("UPDATE sessions SET name=? WHERE id=?", (name, session_id))


def delete_session(session_id: str) -> None:
    """Delete session row (cascades to qa_pairs), then remove output directory."""
    with get_db() as conn:
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    # Remove media + xlsx files from disk
    session_dir = os.path.join(OUTPUT_DIR, session_id)
    try:
        shutil.rmtree(session_dir)
    except FileNotFoundError:
        pass
