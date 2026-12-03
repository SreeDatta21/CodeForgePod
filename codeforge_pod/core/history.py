from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone

from codeforge_pod.core.config import PROJECT_ROOT

# One SQLite file for the whole project, sitting next to codeforge.yaml at
# the project root rather than inside sandbox/. sandbox/ is the AI's own
# jailed workspace; run history is CodeForge Pod's own operating data, and
# the agent itself should never be able to read, write, or delete it
# through a Filesystem or Command Execution tool call.
HISTORY_DB_PATH = PROJECT_ROOT / "codeforge_history.db"

# Status values this chapter's single-agent loop can reach. Chapter 15's
# self-correction loop adds a fourth value, done_needs_human_review, once
# a Reviewer persona and a bounded retry count exist. That is a new value
# appended to this same column later, never a renamed or restructured one.
STATUS_RUNNING = "running"
STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    step TEXT NOT NULL,
    message TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    """Open one short-lived connection to the history database.

    A brand-new connection per call, rather than one long-lived module
    level connection, is deliberate. sqlite3 connections are not safe to
    share across threads or across overlapping asyncio tasks, and Chapter
    18 adds a background daemon that can be writing to this same file
    while a second codeforge history call reads from it. A fresh
    connection per call keeps every transaction short, so two overlapping
    writes queue politely behind busy_timeout instead of raising
    sqlite3.OperationalError: database is locked.
    """
    connection = sqlite3.connect(HISTORY_DB_PATH, timeout=5.0)
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def init_database() -> None:
    """Create the runs and logs tables if they do not exist yet.

    CREATE TABLE IF NOT EXISTS makes this function safe to call on every
    single codeforge invocation, not just the first one. A reader who
    deletes codeforge_history.db to start fresh never has to run a
    separate setup command first; the very next command simply rebuilds
    it.
    """
    with closing(_connect()) as connection, connection:
        connection.executescript(_SCHEMA)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def start_run(prompt: str, provider: str, model: str) -> int:
    """Insert a new runs row with status running and return its id.

    started_at is stamped from inside this function, not by the caller,
    so every run's clock comes from one single source of truth no matter
    whether the trigger is a local CLI command today or, from Chapter 16
    onward, a Task submitted to the A2A server.
    """
    init_database()
    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO runs (prompt, provider, model, status, started_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (prompt, provider, model, STATUS_RUNNING, _now()),
        )
        return int(cursor.lastrowid)


def log_step(run_id: int, step: str, message: str) -> None:
    """Insert one row into logs, tied to run_id, timestamped now.

    step names the stage or tool call this line came from, for example
    user, assistant, write_file, or run_process. Chapter 14 replaces this
    chapter's free-form step names with the four fixed persona names,
    pm, developer, qa_tester, and reviewer, once multiple agents exist.
    Nothing about this column's shape changes then, only which values
    land in it.
    """
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO logs (run_id, step, message, timestamp) VALUES (?, ?, ?, ?)",
            (run_id, step, message, _now()),
        )


def finish_run(run_id: int, status: str) -> None:
    """Stamp a run's final status and finished_at timestamp.

    Every write in this module runs inside a `with connection:` block,
    which commits automatically on a clean exit and rolls back on an
    exception. That single pattern is what section 12.6 has in mind when
    it calls out forgetting to commit as the most common mistake in a
    module like this one: a change that looks correct inside one Python
    process can simply vanish the moment the connection closes if the
    commit itself was never issued.
    """
    with closing(_connect()) as connection, connection:
        connection.execute(
            "UPDATE runs SET status = ?, finished_at = ? WHERE id = ?",
            (status, _now(), run_id),
        )


@dataclass
class RunSummary:
    """One row from the runs table, shaped for the CLI to print."""

    id: int
    prompt: str
    provider: str
    model: str
    status: str
    started_at: str
    finished_at: str | None


@dataclass
class LogLine:
    """One row from the logs table, shaped for the CLI to print."""

    step: str
    message: str
    timestamp: str


def list_recent_runs(limit: int = 10) -> list[RunSummary]:
    """Return the most recent runs, newest first."""
    init_database()
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT id, prompt, provider, model, status, started_at, finished_at "
            "FROM runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [RunSummary(*row) for row in rows]


def get_run_detail(run_id: int) -> tuple[RunSummary, list[LogLine]] | None:
    """Return one run's summary and its full ordered log transcript, or
    None if no run exists with that id.
    """
    init_database()
    with closing(_connect()) as connection:
        run_row = connection.execute(
            "SELECT id, prompt, provider, model, status, started_at, finished_at "
            "FROM runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if run_row is None:
            return None
        log_rows = connection.execute(
            "SELECT step, message, timestamp FROM logs "
            "WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
    return RunSummary(*run_row), [LogLine(*row) for row in log_rows]
