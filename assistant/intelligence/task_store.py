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
from security.sqlite_guard import open_writable_sqlite, verify_directory_trust
from .schemas import StructuredTask, Subtask


DEFAULT_TASK_STATE_PATH = (
    Path.home() / "Library" / "Application Support" / "SHWAN" / "task-state.db"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class TaskStore:
    """Persist structured Intelligence 2.0 task state locally.

    Encryption is REQUIRED by default (fail-closed): callers must supply both
    ``encrypt`` and ``decrypt`` callbacks (typically backed by SHWAN's Keychain
    Fernet cipher). Plaintext persistence is possible only when a caller
    explicitly sets ``require_encryption=False, allow_plaintext=True`` (for
    example, in isolated non-sensitive unit tests).
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        encrypt: Callable[[str], bytes] | None = None,
        decrypt: Callable[[bytes], str] | None = None,
        require_encryption: bool = True,
        allow_plaintext: bool = False,
    ):
        env_path = os.environ.get("SHWAN_TASK_STATE_PATH")
        self.path = Path(path or env_path or DEFAULT_TASK_STATE_PATH)
        if (encrypt is None) != (decrypt is None):
            raise ValueError("Both encrypt and decrypt callbacks must be provided together.")
        if require_encryption and (encrypt is None or decrypt is None):
            raise RuntimeError(
                "TaskStore encryption is required, but no cipher callbacks were provided. "
                "Initialize SHWAN's encryption key (python -m memory.setup_key) or explicitly "
                "pass require_encryption=False, allow_plaintext=True for non-sensitive tests."
            )
        if not require_encryption and not allow_plaintext and (encrypt is None or decrypt is None):
            raise RuntimeError(
                "Plaintext TaskStore storage is disabled unless allow_plaintext=True is set explicitly."
            )
        self._encrypt = encrypt
        self._decrypt = decrypt
        self._require_encryption = bool(require_encryption)
        self._allow_plaintext = bool(allow_plaintext)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        parent = self.path.parent
        if parent.is_symlink():
            raise RuntimeError("TaskStore parent directory must not be a symlink.")
        if parent.exists():
            verify_directory_trust(parent, label="TaskStore")
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path == DEFAULT_TASK_STATE_PATH:
            os.chmod(parent, 0o700)
        connection = open_writable_sqlite(
            self.path,
            allow_create=True,
            enforce_mode=0o600,
            label="TaskStore",
            sqlite_connect=sqlite3.connect,
        )
        connection.row_factory = sqlite3.Row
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
                    encrypted INTEGER NOT NULL DEFAULT 1,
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
            try:
                encoded = self._encrypt(raw)
            except Exception:
                record_security_event(
                    "task_state_encrypt_failed",
                    operation="task_state",
                    decision="blocked",
                    reason_code="cipher_error",
                    source="task_store",
                )
                raise RuntimeError(
                    "Failed to encrypt task state; write blocked to prevent plaintext persistence."
                ) from None
            if not isinstance(encoded, (bytes, bytearray)) or not encoded:
                raise RuntimeError(
                    "TaskStore encryptor returned invalid ciphertext; write blocked."
                )
            return bytes(encoded), 1
        if not self._allow_plaintext or self._require_encryption:
            raise RuntimeError(
                "TaskStore encryption is required; refusing to write plaintext task state."
            )
        return raw.encode("utf-8"), 0

    def _decode_payload(self, blob: bytes, encrypted: int) -> dict[str, Any]:
        if encrypted:
            if self._decrypt is None:
                raise RuntimeError(
                    "Encrypted task state cannot be read without a decryptor."
                )
            try:
                raw = self._decrypt(bytes(blob))
            except Exception:
                record_security_event(
                    "task_state_decrypt_failed",
                    operation="task_state",
                    decision="blocked",
                    reason_code="cipher_decrypt_failed",
                    source="task_store",
                )
                raise RuntimeError(
                    "Failed to decrypt task state record; ciphertext may be corrupted "
                    "or the encryption key does not match."
                ) from None
        else:
            if self._require_encryption and not self._allow_plaintext:
                raise RuntimeError(
                    "Unencrypted task state record encountered while encryption is required."
                )
            try:
                raw = bytes(blob).decode("utf-8")
            except UnicodeDecodeError:
                raise RuntimeError("Task state record is corrupted and cannot be decoded.") from None

        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            raise RuntimeError("Task state record is corrupted and cannot be parsed.") from None
        if not isinstance(parsed, dict) or not parsed.get("task_id"):
            raise RuntimeError("Task state record is malformed.")
        return parsed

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
