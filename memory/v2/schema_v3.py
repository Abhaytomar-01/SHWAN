"""Additive, backward-compatible Memory Engine Schema v3 definitions and migration.

Design principles:
- Extends the existing encrypted ``memory.db`` (never creates a parallel DB).
- Tracks schema version via both ``PRAGMA user_version`` and ``schema_migrations``.
- Uses conservative ``LEGACY_DEFAULT_CONFIDENCE = 0.6`` for pre-v3 records
  (never fabricates confidence=1.0).
- Stores sensitive text fields encrypted via existing Fernet Keychain cipher;
  deduplication/uniqueness hashes use HMAC-SHA256 keyed by the encryption key.
- Never runs automatically against the live database without explicit
  authorization and a verified pre-migration backup.
"""

from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import sqlite3

from memory.authorization import consume_memory_write_grant
from security.audit import record_security_event
from security.sqlite_guard import open_exclusive_backup_file, open_readonly_sqlite, open_writable_sqlite
from .normalization import normalize_text


SCHEMA_VERSION = 3
LEGACY_DEFAULT_CONFIDENCE = 0.6

SENSITIVITY_LEVELS = frozenset({"low", "normal", "sensitive", "restricted"})
PROJECT_STATUSES = frozenset({"active", "paused", "completed", "archived"})
EPISODE_EVENT_TYPES = frozenset({
    "decision",
    "milestone",
    "outcome",
    "preference_change",
    "user_note",
    "task_outcome",
})
EPISODE_STATUSES = frozenset({"active", "archived", "superseded", "soft_deleted"})
LINK_ENTITY_TYPES = frozenset({"memory", "episode", "project", "task_run"})
LINK_RELATION_TYPES = frozenset({
    "supersedes",
    "duplicates",
    "contradicts",
    "supports",
    "relates_to_project",
    "relates_to_task_run",
    "derived_from",
})


V3_MEMORY_COLUMNS = {
    "updated_at": "TEXT",
    "confidence": "REAL",
    "valid_from": "TEXT",
    "valid_until": "TEXT",
    "sensitivity": "TEXT",
    "embedding_model": "TEXT",
    "embedding_dim": "INTEGER",
    "project_id": "TEXT",
    "tags": "TEXT",
}

V3_HISTORY_COLUMNS = {
    "old_sensitivity": "TEXT",
    "new_sensitivity": "TEXT",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_confidence(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("confidence must be a number between 0.0 and 1.0.")
    result = float(value)
    if not (0.0 <= result <= 1.0):
        raise ValueError("confidence must be between 0.0 and 1.0.")
    return result


def validate_sensitivity(value: str | None) -> str:
    level = (value or "normal").strip().casefold()
    if level not in SENSITIVITY_LEVELS:
        raise ValueError(f"Invalid sensitivity level: {value!r}")
    return level


def validate_iso_timestamp(value: str | None, *, field_name: str = "timestamp") -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    datetime.fromisoformat(text.replace("Z", "+00:00"))
    return text


def keyed_digest(namespace: str, value: str, *, key_material: bytes | None = None) -> str:
    """Compute an HMAC-SHA256 digest keyed from the active Keychain key.

    Produces deterministic uniqueness/lookup tokens without exposing plaintext
    names or summaries when the database file is inspected offline.
    """
    from memory import database

    master_key = key_material if key_material is not None else database.get_hmac_key()
    derived = hmac.new(
        bytes(master_key),
        f"shwan-memory-v3:{namespace}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    normalized = normalize_text(value)
    return hmac.new(derived, normalized.encode("utf-8"), hashlib.sha256).hexdigest()


def _add_missing_columns(cursor: sqlite3.Cursor, table_name: str, definitions: dict[str, str]) -> None:
    existing = {row[1] for row in cursor.execute(f"PRAGMA table_info({table_name})")}
    for col_name, col_type in definitions.items():
        if col_name not in existing:
            cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")


def get_schema_version(connection: sqlite3.Connection) -> int:
    user_ver = int(connection.execute("PRAGMA user_version").fetchone()[0] or 0)
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    if "schema_migrations" in tables:
        row = connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        mig_ver = int(row[0] or 0) if row else 0
        return max(user_ver, mig_ver)
    return user_ver


def apply_v3_schema(connection: sqlite3.Connection, *, request_id: str | None = None) -> bool:
    """Apply additive Schema v3 tables, columns, backfills, and indexes inside a transaction.

    Caller must hold ``BEGIN IMMEDIATE`` and commit/rollback around this call.
    Returns ``True`` if an upgrade occurred, ``False`` if already at v3+.
    """
    cursor = connection.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at TEXT NOT NULL,
            request_id TEXT
        )
    """)

    current_version = get_schema_version(connection)
    _add_missing_columns(cursor, "memories", V3_MEMORY_COLUMNS)
    _add_missing_columns(cursor, "memory_history", V3_HISTORY_COLUMNS)

    # Conservative, explicitly documented backfill for legacy rows.
    # Never assigns confidence = 1.0 to legacy records.
    cursor.execute("""
        UPDATE memories
        SET updated_at = COALESCE(updated_at, created_at),
            valid_from = COALESCE(valid_from, created_at),
            confidence = COALESCE(confidence, ?),
            sensitivity = COALESCE(sensitivity, 'normal')
        WHERE updated_at IS NULL
           OR valid_from IS NULL
           OR confidence IS NULL
           OR sensitivity IS NULL
    """, (LEGACY_DEFAULT_CONFIDENCE,))

    # Backfill history sensitivity ONLY from an existing parent row.
    # Orphan history rows remain NULL so they fail closed on ordinary reads.
    cursor.execute("""
        UPDATE memory_history
        SET old_sensitivity = COALESCE(
                old_sensitivity,
                (SELECT sensitivity FROM memories WHERE memories.id = memory_history.memory_id)
            ),
            new_sensitivity = COALESCE(
                new_sensitivity,
                (SELECT sensitivity FROM memories WHERE memories.id = memory_history.memory_id)
            )
        WHERE (old_sensitivity IS NULL OR new_sensitivity IS NULL)
          AND EXISTS (SELECT 1 FROM memories WHERE memories.id = memory_history.memory_id)
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            project_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            name_hash TEXT NOT NULL UNIQUE,
            description TEXT,
            status TEXT NOT NULL DEFAULT 'active'
                CHECK(status IN ('active', 'paused', 'completed', 'archived')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            metadata TEXT,
            request_id TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS episodes (
            episode_id TEXT PRIMARY KEY,
            summary TEXT NOT NULL,
            event_type TEXT NOT NULL
                CHECK(event_type IN ('decision', 'milestone', 'outcome',
                                     'preference_change', 'user_note', 'task_outcome')),
            source TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            confidence REAL CHECK(confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
            sensitivity TEXT NOT NULL DEFAULT 'normal'
                CHECK(sensitivity IN ('low', 'normal', 'sensitive', 'restricted')),
            project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
            task_run_id TEXT,
            provenance TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
                CHECK(status IN ('active', 'archived', 'superseded', 'soft_deleted')),
            dedup_key TEXT UNIQUE,
            request_id TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_links (
            link_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_type TEXT NOT NULL
                CHECK(source_type IN ('memory', 'episode', 'project', 'task_run')),
            source_id TEXT NOT NULL,
            target_type TEXT NOT NULL
                CHECK(target_type IN ('memory', 'episode', 'project', 'task_run')),
            target_id TEXT NOT NULL,
            relation_type TEXT NOT NULL
                CHECK(relation_type IN ('supersedes', 'duplicates', 'contradicts',
                                        'supports', 'relates_to_project',
                                        'relates_to_task_run', 'derived_from')),
            provenance TEXT,
            confidence REAL CHECK(confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
            created_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
                CHECK(status IN ('active', 'archived')),
            request_id TEXT,
            UNIQUE(source_type, source_id, target_type, target_id, relation_type)
        )
    """)

    # Targeted indexes for retrieval, project isolation, history, and relationship lookup.
    index_statements = (
        "CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at)",
        "CREATE INDEX IF NOT EXISTS idx_memories_updated_at ON memories(updated_at)",
        "CREATE INDEX IF NOT EXISTS idx_memories_memory_type ON memories(memory_type)",
        "CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category)",
        "CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)",
        "CREATE INDEX IF NOT EXISTS idx_memories_project_id ON memories(project_id)",
        "CREATE INDEX IF NOT EXISTS idx_memory_history_memory_id ON memory_history(memory_id)",
        "CREATE INDEX IF NOT EXISTS idx_projects_status ON projects(status)",
        "CREATE INDEX IF NOT EXISTS idx_episodes_project_id ON episodes(project_id)",
        "CREATE INDEX IF NOT EXISTS idx_episodes_task_run_id ON episodes(task_run_id)",
        "CREATE INDEX IF NOT EXISTS idx_episodes_status_created ON episodes(status, created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_memory_links_source ON memory_links(source_type, source_id, status)",
        "CREATE INDEX IF NOT EXISTS idx_memory_links_target ON memory_links(target_type, target_id, status)",
        "CREATE INDEX IF NOT EXISTS idx_memory_links_relation ON memory_links(relation_type, status)",
    )
    for sql in index_statements:
        cursor.execute(sql)

    upgraded = current_version < SCHEMA_VERSION
    if upgraded:
        cursor.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at, request_id) "
            "VALUES (?, ?, ?, ?)",
            (
                SCHEMA_VERSION,
                "Additive Memory 2.0 schema: metadata columns, projects, episodes, memory_links, indexes",
                utc_now_iso(),
                request_id,
            ),
        )
        cursor.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return upgraded


def _create_verified_backup(db_path: Path, backup_path: Path) -> None:
    open_exclusive_backup_file(backup_path, mode=0o600)
    try:
        source = open_readonly_sqlite(db_path, label="Memory database")
        try:
            backup = open_writable_sqlite(
                backup_path, allow_create=False, enforce_mode=0o600, label="Backup"
            )
            try:
                source.backup(backup)
                check = backup.execute("PRAGMA integrity_check").fetchone()[0]
                if check != "ok":
                    raise RuntimeError(f"Pre-migration backup integrity check failed: {check}")
            finally:
                backup.close()
        finally:
            source.close()
    except Exception:
        try:
            backup_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def migrate_to_v3(
    *,
    authorization=None,
    backup_path: str | Path | None = None,
) -> dict:
    """Perform an authorized, backed-up, transactional, idempotent migration to Schema v3."""
    from memory import database

    request = {"target_schema_version": SCHEMA_VERSION}
    if not consume_memory_write_grant(authorization, "migrate_memory_schema_v3", request):
        record_security_event(
            "authorization_denied",
            operation="migrate_memory_schema_v3",
            decision="denied",
            reason_code="missing_or_invalid_grant",
            source="memory_schema_v3",
        )
        raise PermissionError("A valid one-use authorization is required for Schema v3 migration.")

    # Fail closed if encryption key is unavailable before modifying anything.
    database.get_cipher()

    db_path = Path(database.DATABASE_PATH)
    # Check idempotency read-only before creating a backup.
    if db_path.exists():
        ro = open_readonly_sqlite(db_path, label="Memory database")
        try:
            existing_ver = get_schema_version(ro)
        finally:
            ro.close()
        if existing_ver >= SCHEMA_VERSION:
            record_security_event(
                "memory_write",
                operation="migrate_memory_schema_v3",
                request_id=authorization.request_id,
                grant_id=authorization.grant_id,
                decision="noop",
                result="already_v3",
                source=authorization.source,
            )
            return {"upgraded": False, "schema_version": existing_ver, "backup_path": None}

        if backup_path is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_file = db_path.parent / f"{db_path.stem}_before_v3_{stamp}.db"
        else:
            backup_file = Path(backup_path)
        _create_verified_backup(db_path, backup_file)
    else:
        backup_file = None

    connection = database._connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        upgraded = apply_v3_schema(connection, request_id=authorization.request_id)
        record_security_event(
            "memory_write_commit_pending",
            operation="migrate_memory_schema_v3",
            request_id=authorization.request_id,
            grant_id=authorization.grant_id,
            decision="pending",
            source=authorization.source,
        )
        connection.commit()
        final_ver = get_schema_version(connection)
        record_security_event(
            "memory_write",
            operation="migrate_memory_schema_v3",
            request_id=authorization.request_id,
            grant_id=authorization.grant_id,
            decision="success",
            result="upgraded" if upgraded else "already_v3",
            source=authorization.source,
        )
        return {
            "upgraded": upgraded,
            "schema_version": final_ver,
            "backup_path": str(backup_file) if backup_file else None,
        }
    except Exception:
        connection.rollback()
        record_security_event(
            "memory_write_failed",
            operation="migrate_memory_schema_v3",
            request_id=authorization.request_id,
            grant_id=authorization.grant_id,
            decision="failed",
            reason_code="migration_exception",
            source=authorization.source,
        )
        raise
    finally:
        connection.close()
