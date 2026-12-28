"""Local persistent task state for Intelligence 2.0.

Separate from ordinary conversation transcripts and from Memory 2.0.
Never exposed directly to LLMs. Supports optional Fernet encryption for
stored task payloads and safe crash/restart recovery.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable

from security.audit import record_security_event
from .schemas import StructuredTask, Subtask


DEFAULT_TASK_STATE_PATH = (
    Path.home() / "Library" / "Application Support" / "SHWAN" / "task-state.db"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class TaskStore:
    def __init__(
        self,
        path: str | Path | None = None,
        *,
        encrypt: Callable[[str], bytes] | None = None,
        decrypt: Callable[[bytes], str] | None = None,
    ):
        env_path = os.environ.get("SHWAN_TASK_STATE_PATH")
        self.path = Path(path or env_path or DEFAULT_TASK_STATE_PATH)
        self._encrypt = encrypt
        self._decrypt = decrypt
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self.path, flags, 0o600)
        try:
            os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _init_schema(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS task_runs (
                    task_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    request_kind TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    encrypted INTEGER NOT NULL DEFAULT 0,
                    payload BLOB NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_runs_status_updated
                ON task_runs (status, updated_at DESC)
                """
            )
            connection.commit()

    def _encode_payload(self, data: dict[str, Any]) -> tuple[bytes, int]:
        raw = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
        if self._encrypt is not None:
            return self._encrypt(raw), 1
        return raw.encode("utf-8"), 0

    def _decode_payload(self, blob: bytes, encrypted: int) -> dict[str, Any]:
        if encrypted:
            if self._decrypt is None:
                raise RuntimeError("Encrypted task state cannot be read without a decryptor.")
            raw = self._decrypt(bytes(blob))
        else:
            raw = bytes(blob).decode("utf-8")
        return json.loads(raw)

    def save_task(self, task: StructuredTask) -> None:
        task.updated_at = _utc_now()
        payload, encrypted = self._encode_payload(task.to_dict())
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO task_runs
                    (task_id, status, request_kind, provenance, created_at, updated_at, encrypted, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status = excluded.status,
                    request_kind = excluded.request_kind,
                    provenance = excluded.provenance,
                    updated_at = excluded.updated_at,
                    encrypted = excluded.encrypted,
                    payload = excluded.payload
                """,
                (
                    task.task_id,
                    task.status,
                    task.request_kind,
                    task.provenance,
                    task.created_at,
                    task.updated_at,
                    encrypted,
                    payload,
                ),
            )
            connection.commit()

    def get_task(self, task_id: str) -> StructuredTask | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT encrypted, payload FROM task_runs WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        return StructuredTask.from_dict(self._decode_payload(row["payload"], row["encrypted"]))

    def list_tasks(self, status: str | None = None, limit: int = 20) -> list[StructuredTask]:
        with self._lock, self._connect() as connection:
            if status is not None:
                rows = connection.execute(
                    "SELECT encrypted, payload FROM task_runs WHERE status = ? "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (status, max(1, int(limit))),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT encrypted, payload FROM task_runs "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        return [StructuredTask.from_dict(self._decode_payload(r["payload"], r["encrypted"])) for r in rows]

    def latest_resumable_task(self) -> StructuredTask | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT encrypted, payload FROM task_runs "
                "WHERE status IN ('interrupted', 'running', 'requires_input', 'pending') "
                "ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return StructuredTask.from_dict(self._decode_payload(row["payload"], row["encrypted"]))

    def mark_interrupted_running_tasks(self) -> int:
        """Recover safely after a crash or abrupt exit.

        - Completed subtasks stay completed (never repeated).
        - Non-idempotent subtasks caught in 'running' become 'unknown' so they
          are not blindly re-executed without user confirmation.
        - Idempotent subtasks caught in 'running' revert to 'pending'.
        """
        recovered = 0
        for task in self.list_tasks(status="running", limit=100):
            changed = False
            for sub in task.subtasks:
                if sub.status == "running":
                    if sub.idempotent:
                        sub.status = "pending"
                    else:
                        sub.status = "unknown"
                        sub.failure_kind = "interrupted"
                        sub.failure_message = (
                            "Interrupted mid-execution; verify before retrying non-idempotent step."
                        )
                    changed = True
            task.status = "interrupted"
            if changed or task.status == "interrupted":
                self.save_task(task)
                record_security_event(
                    "task_recovered_interrupted",
                    operation="task_state",
                    request_id=task.task_id,
                    decision="interrupted",
                    source="task_store",
                )
                recovered += 1
        return recovered
