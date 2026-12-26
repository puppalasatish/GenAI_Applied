"""Durable run state in SQLite, with optimistic locking so a run cannot be resumed twice."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


class Status(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class RunState:
    id: str
    request: str
    status: Status = Status.RUNNING
    messages: list[dict[str, Any]] = field(default_factory=list)  # Message.to_dict()
    pending: dict[str, Any] | None = None  # {"id", "name", "arguments", "reason"}
    remaining_calls: list[dict[str, Any]] = field(default_factory=list)
    audit: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    version: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> RunState:
        data = json.loads(raw)
        data["status"] = Status(data["status"])
        return cls(**data)


class ConcurrentUpdateError(RuntimeError):
    """Someone else saved this run after we loaded it."""


class CheckpointStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS runs ("
            " id TEXT PRIMARY KEY, status TEXT NOT NULL, version INTEGER NOT NULL,"
            " updated_at TEXT NOT NULL, state TEXT NOT NULL)"
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def save(self, run: RunState) -> None:
        """Insert or update; fails if the stored version is not the one we loaded."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        expected = run.version
        run.version += 1
        with self.conn:
            if expected == 0:
                try:
                    self.conn.execute(
                        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                        (run.id, run.status, run.version, now, run.to_json()),
                    )
                except sqlite3.IntegrityError as exc:
                    run.version = expected
                    raise ConcurrentUpdateError(f"run {run.id} already exists") from exc
                return
            cur = self.conn.execute(
                "UPDATE runs SET status=?, version=?, updated_at=?, state=?"
                " WHERE id=? AND version=?",
                (run.status, run.version, now, run.to_json(), run.id, expected),
            )
            if cur.rowcount != 1:
                run.version = expected
                raise ConcurrentUpdateError(f"run {run.id} was modified by someone else")

    def load(self, run_id: str) -> RunState:
        row = self.conn.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run {run_id}")
        return RunState.from_json(row[0])

    def list(self, status: Status | None = None) -> list[tuple[str, str, str]]:
        sql, args = "SELECT id, status, updated_at FROM runs", ()
        if status:
            sql, args = sql + " WHERE status=?", (str(status),)
        return self.conn.execute(sql + " ORDER BY updated_at, id", args).fetchall()
