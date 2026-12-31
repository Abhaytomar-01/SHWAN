
import sqlite3
import json
import keyring
import os
import threading
from uuid import uuid4

from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken
from memory.authorization import consume_memory_write_grant
from security.audit import record_security_event
from security.sqlite_guard import (
    open_readonly_sqlite,
    open_writable_sqlite,
    verify_safe_db_path,
)


# ==========================================
# CONFIGURATION
# ==========================================

DATABASE_PATH = Path(__file__).resolve().parent / "memory.db"

KEYCHAIN_SERVICE = "SHWAN"
KEYCHAIN_ACCOUNT = "memory-encryption-key"

MAX_ENCRYPTION_LAYERS = 20

_cipher = None
_digest_key_bytes = None
_cipher_lock = threading.RLock()

# Sentinel distinguishing an omitted optional update field from an explicit None.
UNSET = object()


# ==========================================
# ENCRYPTION ENGINE
# ==========================================

def get_cipher():

    global _cipher, _digest_key_bytes

    if _cipher is not None:
        return _cipher

    with _cipher_lock:
        if _cipher is not None:
            return _cipher

        key = keyring.get_password(
            KEYCHAIN_SERVICE,
            KEYCHAIN_ACCOUNT
        )

        if key is None:
            raise RuntimeError(
                "SHWAN encryption key not found in macOS Keychain. "
                "No replacement key will be generated automatically."
            )

        key_bytes = key.encode("utf-8")
        _cipher = Fernet(key_bytes)
        _digest_key_bytes = key_bytes
        return _cipher


def get_hmac_key():
    """Return the Keychain-backed key material used for HMAC-SHA256 digests."""
    global _digest_key_bytes

    if _digest_key_bytes is None:
        get_cipher()
    if _digest_key_bytes is None:
        raise RuntimeError(
            "SHWAN digest key material is unavailable. "
            "No unkeyed or plaintext fallback is permitted."
        )
    return _digest_key_bytes


def _decrypt_all_layers(value):

    if value is None:
        return None

    cipher = get_cipher()
    layers = 0

    while isinstance(value, str) and value.startswith("gAAAA"):

        if layers >= MAX_ENCRYPTION_LAYERS:
            raise RuntimeError(
                "Maximum encryption depth exceeded."
            )

        try:

            decrypted = cipher.decrypt(
                value.encode("utf-8")
            ).decode("utf-8")

        except InvalidToken as error:

            raise RuntimeError(
                "An encrypted memory value could not be decrypted. "
                "Check the Keychain key and database integrity."
            ) from error

        value = decrypted
        layers += 1

    return value


def is_encrypted(value):

    if not isinstance(value, str):
        return False

    if not value.startswith("gAAAA"):
        return False

    try:

        get_cipher().decrypt(
            value.encode("utf-8")
        )

        return True

    except InvalidToken:

        return False


def encrypt_value(value):

    if value is None:
        return None

    plain_value = _decrypt_all_layers(str(value))

    return get_cipher().encrypt(
        plain_value.encode("utf-8")
    ).decode("utf-8")


def decrypt_value(value):

    return _decrypt_all_layers(value)


# ==========================================
# EMBEDDING VALIDATION
# ==========================================

def is_valid_embedding(embedding_data):

    if not embedding_data:
        return False

    try:

        embedding = json.loads(embedding_data)

        if not isinstance(embedding, list):
            return False

        if not embedding:
            return False

        return all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            for value in embedding
        )

    except (ValueError, TypeError, json.JSONDecodeError):

        return False


# ==========================================
# DATABASE CONNECTION
# ==========================================

def _verify_safe_db_path(db_path: Path, *, allow_create: bool = False) -> Path:
    return verify_safe_db_path(db_path, allow_create=allow_create, label="Memory database")


def connect_db_readonly(db_path: str | Path):
    """Open ``db_path`` read-only via a verified file descriptor (/dev/fd)."""
    return open_readonly_sqlite(
        db_path,
        label="Memory database",
        os_open=os.open,
        sqlite_connect=sqlite3.connect,
    )


def connect_db():
    """Return a descriptor-backed read-only connection for consumers."""
    return connect_db_readonly(DATABASE_PATH)


def _connect_db():
    """Internal writable connection; write APIs validate grants before using it.

    Enforces trusted non-symlink parent directory, non-symlink target and
    sidecars, O_NOFOLLOW, regular-file & single-link checks, owner check,
    0o600 permissions, and immediate post-open inode verification.
    See ``security/sqlite_guard.py`` for the honest macOS TOCTOU threat model.
    """
    return open_writable_sqlite(
        DATABASE_PATH,
        allow_create=True,
        enforce_mode=0o600,
        label="Memory database",
        os_open=os.open,
        sqlite_connect=sqlite3.connect,
    )


def _require_write_authorization(authorization, operation, request, *, resource_id=UNSET):
    effective_resource = request.get("memory_id") if resource_id is UNSET else resource_id
    if not consume_memory_write_grant(authorization, operation, request,
                                     resource_id=effective_resource):
        record_security_event("authorization_denied", operation=operation,
                              decision="denied", reason_code="missing_or_invalid_grant",
                              source="memory_database")
        raise PermissionError("A valid one-use memory authorization is required.")


def _prior_receipt(connection, authorization, operation):
    row = connection.execute(
        "SELECT operation, result_id FROM memory_write_receipts WHERE request_id = ?",
        (authorization.request_id,),
    ).fetchone()
    if row is None:
        return False, None
    if row[0] != operation:
        raise PermissionError("Request identity was already used for a different write.")
    return True, row[1]


def _record_receipt(connection, authorization, operation, result_id):
    connection.execute(
        "INSERT INTO memory_write_receipts (request_id, operation, result_id) "
        "VALUES (?, ?, ?)",
        (authorization.request_id, operation, result_id),
    )


def _commit_authorized_write(connection, authorization, operation, result_id):
    record_security_event("memory_write_commit_pending", operation=operation,
                          subject_id=result_id, request_id=authorization.request_id,
                          grant_id=authorization.grant_id, decision="pending",
                          source=authorization.source)
    connection.commit()
    record_security_event("memory_write", operation=operation,
                          subject_id=result_id, request_id=authorization.request_id,
                          grant_id=authorization.grant_id, decision="success",
                          result="committed", source=authorization.source)


# ==========================================
# SCHEMA MIGRATION HELPERS
# ==========================================

def add_missing_columns(cursor, table_name, definitions):

    cursor.execute(
        f"PRAGMA table_info({table_name})"
    )

    existing_columns = {
        column[1]
        for column in cursor.fetchall()
    }

    for column_name, column_type in definitions.items():

        if column_name not in existing_columns:

            cursor.execute(
                f"ALTER TABLE {table_name} "
                f"ADD COLUMN {column_name} {column_type}"
            )


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

def create_tables(connection, *, authorization=None):
    _require_write_authorization(authorization, "initialize_memory_schema",
                                 {"schema_version": 2})
    record_security_event("memory_write_started", operation="initialize_memory_schema",
                          request_id=authorization.request_id,
                          grant_id=authorization.grant_id, decision="started",
                          source=authorization.source)
    connection.execute("BEGIN IMMEDIATE")
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Existing memory columns
    add_missing_columns(
        cursor,
        "memories",
        {
            "embedding": "TEXT",
            "memory_type": "TEXT",
            "subject": "TEXT",
            "status": "TEXT",
            "attribute": "TEXT",
            "value": "TEXT",
            "source": "TEXT",
            "request_id": "TEXT"
        }
    )

    # Existing history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_id INTEGER NOT NULL,
            old_category TEXT NOT NULL,
            old_content TEXT NOT NULL,
            old_embedding TEXT,
            new_category TEXT NOT NULL,
            new_content TEXT NOT NULL,
            new_embedding TEXT,
            changed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Add metadata history columns safely
    add_missing_columns(
        cursor,
        "memory_history",
        {
            "old_memory_type": "TEXT",
            "old_subject": "TEXT",
            "old_status": "TEXT",
            "new_memory_type": "TEXT",
            "new_subject": "TEXT",
            "new_status": "TEXT",
            "old_attribute": "TEXT",
            "old_value": "TEXT",
            "old_source": "TEXT",
            "new_attribute": "TEXT",
            "new_value": "TEXT",
            "new_source": "TEXT",
            "request_id": "TEXT"
        }
    )

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_write_receipts (
            request_id TEXT PRIMARY KEY,
            operation TEXT NOT NULL,
            result_id INTEGER,
            applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)

    record_security_event("memory_write_commit_pending", operation="initialize_memory_schema",
                          request_id=authorization.request_id,
                          grant_id=authorization.grant_id, decision="pending",
                          source=authorization.source)
    connection.commit()
    record_security_event("memory_write", operation="initialize_memory_schema",
                          request_id=authorization.request_id,
                          grant_id=authorization.grant_id, decision="success",
                          result="committed", source=authorization.source)


def _append_memory_history(cursor, memory_id, old_values, new_values, request_id):
    hist_cols = {row[1] for row in cursor.execute("PRAGMA table_info(memory_history)")}
    has_sens = "old_sensitivity" in hist_cols and "new_sensitivity" in hist_cols
    if has_sens:
        cursor.execute("""
            INSERT INTO memory_history (
                memory_id, old_category, old_content, old_embedding,
                new_category, new_content, new_embedding, old_memory_type,
                old_subject, old_status, new_memory_type, new_subject,
                new_status, old_attribute, old_value, old_source,
                new_attribute, new_value, new_source, request_id,
                old_sensitivity, new_sensitivity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (memory_id, old_values["category"], old_values["content"],
              old_values["embedding"], new_values["category"], new_values["content"],
              new_values["embedding"], old_values["memory_type"], old_values["subject"],
              old_values["status"], new_values["memory_type"], new_values["subject"],
              new_values["status"], old_values["attribute"], old_values["value"],
              old_values["source"], new_values["attribute"], new_values["value"],
              new_values["source"], request_id,
              old_values.get("sensitivity"), new_values.get("sensitivity")))
    else:
        cursor.execute("""
            INSERT INTO memory_history (
                memory_id, old_category, old_content, old_embedding,
                new_category, new_content, new_embedding, old_memory_type,
                old_subject, old_status, new_memory_type, new_subject,
                new_status, old_attribute, old_value, old_source,
                new_attribute, new_value, new_source, request_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (memory_id, old_values["category"], old_values["content"],
              old_values["embedding"], new_values["category"], new_values["content"],
              new_values["embedding"], old_values["memory_type"], old_values["subject"],
              old_values["status"], new_values["memory_type"], new_values["subject"],
              new_values["status"], old_values["attribute"], old_values["value"],
              old_values["source"], new_values["attribute"], new_values["value"],
              new_values["source"], request_id))


def _fetch_memory_snapshot(cursor, memory_id):
    mem_cols = {row[1] for row in cursor.execute("PRAGMA table_info(memories)")}
    has_sens = "sensitivity" in mem_cols
    if has_sens:
        row = cursor.execute("""
            SELECT category, content, embedding, memory_type, subject, status,
                   attribute, value, source, sensitivity
            FROM memories WHERE id = ?
        """, (memory_id,)).fetchone()
        if row is None:
            return None
        return dict(zip(("category", "content", "embedding", "memory_type", "subject",
                         "status", "attribute", "value", "source", "sensitivity"), row))
    row = cursor.execute("""
        SELECT category, content, embedding, memory_type, subject, status,
               attribute, value, source
        FROM memories WHERE id = ?
    """, (memory_id,)).fetchone()
    if row is None:
        return None
    return dict(zip(("category", "content", "embedding", "memory_type", "subject",
                     "status", "attribute", "value", "source"), row))


# ==========================================
# MEMORY STORAGE
# ==========================================

def _table_columns(connection, table_name):
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table_name})")}


def _table_exists(connection, table_name):
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def save_memory(
    category,
    content,
    embedding=None,
    memory_type=None,
    subject=None,
    status=None,
    attribute=None,
    value=None,
    source=None,
    *,
    confidence=UNSET,
    valid_from=UNSET,
    valid_until=UNSET,
    sensitivity=UNSET,
    embedding_model=UNSET,
    embedding_dim=UNSET,
    project_id=UNSET,
    tags=UNSET,
    authorization=None
):

    request = dict(category=category, content=content, embedding=embedding,
                   memory_type=memory_type, subject=subject, status=status,
                   attribute=attribute, value=value, source=source)
    v3_optional = {
        "confidence": confidence,
        "valid_from": valid_from,
        "valid_until": valid_until,
        "sensitivity": sensitivity,
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "project_id": project_id,
        "tags": tags,
    }
    for key, val in v3_optional.items():
        if val is not UNSET:
            request[key] = val
    _require_write_authorization(authorization, "save_memory", request)

    from memory.v2.schema_v3 import (
        utc_now_iso, validate_confidence, validate_iso_timestamp, validate_sensitivity,
    )
    if confidence is not UNSET:
        confidence = validate_confidence(confidence)
    if valid_from is not UNSET:
        valid_from = validate_iso_timestamp(valid_from, field_name="valid_from")
    if valid_until is not UNSET:
        valid_until = validate_iso_timestamp(valid_until, field_name="valid_until")
    if sensitivity is not UNSET:
        sensitivity = validate_sensitivity(sensitivity)
    if embedding_dim is UNSET and isinstance(embedding, list) and embedding:
        inferred_dim = len(embedding)
    else:
        inferred_dim = None if embedding_dim is UNSET else int(embedding_dim) if embedding_dim is not None else None
    if tags is not UNSET and tags is not None:
        if not isinstance(tags, (list, tuple)) or not all(isinstance(t, str) for t in tags):
            raise ValueError("tags must be a sequence of strings.")
        tags_encoded = encrypt_value(json.dumps(list(tags)))
    else:
        tags_encoded = None

    connection = _connect_db()

    try:

        connection.execute("BEGIN IMMEDIATE")
        replay, prior_id = _prior_receipt(connection, authorization, "save_memory")
        if replay:
            connection.commit()
            return prior_id

        cursor = connection.cursor()

        encrypted_category = encrypt_value(category)
        encrypted_content = encrypt_value(content)

        embedding_data = (
            json.dumps(embedding)
            if embedding is not None
            else None
        )

        encrypted_embedding = encrypt_value(embedding_data)

        encrypted_type = encrypt_value(memory_type)
        encrypted_subject = encrypt_value(subject)
        encrypted_status = encrypt_value(status)

        cols = [
            "category", "content", "embedding", "memory_type",
            "subject", "status", "attribute", "value", "source", "request_id",
        ]
        vals = [
            encrypted_category,
            encrypted_content,
            encrypted_embedding,
            encrypted_type,
            encrypted_subject,
            encrypted_status,
            encrypt_value(attribute),
            encrypt_value(value),
            encrypt_value(source),
            authorization.request_id,
        ]

        existing_cols = _table_columns(connection, "memories")
        if "updated_at" in existing_cols:
            now_iso = utc_now_iso()
            cols.append("updated_at")
            vals.append(now_iso)
            if "valid_from" in existing_cols:
                cols.append("valid_from")
                vals.append(now_iso if valid_from is UNSET else valid_from)
            if "valid_until" in existing_cols and valid_until is not UNSET:
                cols.append("valid_until")
                vals.append(valid_until)
            if "confidence" in existing_cols and confidence is not UNSET:
                cols.append("confidence")
                vals.append(confidence)
            if "sensitivity" in existing_cols:
                cols.append("sensitivity")
                vals.append("normal" if sensitivity is UNSET else sensitivity)
            if "embedding_model" in existing_cols and embedding_model is not UNSET:
                cols.append("embedding_model")
                vals.append(embedding_model)
            if "embedding_dim" in existing_cols and inferred_dim is not None:
                cols.append("embedding_dim")
                vals.append(inferred_dim)
            if "project_id" in existing_cols and project_id is not UNSET:
                if project_id is not None and _table_exists(connection, "projects"):
                    if not cursor.execute(
                        "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
                    ).fetchone():
                        raise LookupError(f"Referenced project_id does not exist: {project_id}")
                cols.append("project_id")
                vals.append(project_id)
            if "tags" in existing_cols and tags is not UNSET:
                cols.append("tags")
                vals.append(tags_encoded)

        placeholders = ", ".join("?" for _ in cols)
        cursor.execute(
            f"INSERT INTO memories ({', '.join(cols)}) VALUES ({placeholders})",
            tuple(vals),
        )

        result_id = cursor.lastrowid
        _record_receipt(connection, authorization, "save_memory", result_id)
        _commit_authorized_write(connection, authorization, "save_memory", result_id)
        return result_id

    except Exception:
        connection.rollback()
        raise

    finally:

        connection.close()


def save_memory_with_replacements(category, content, embedding=None, memory_type=None,
                                 subject=None, status=None, attribute=None, value=None,
                                 source=None, replace_ids=(), *, authorization=None):
    """Insert a fact and supersede selected prior facts in one transaction."""
    replace_ids = tuple(dict.fromkeys(replace_ids))
    request = dict(category=category, content=content, embedding=embedding,
                   memory_type=memory_type, subject=subject, status=status,
                   attribute=attribute, value=value, source=source,
                   replace_ids=replace_ids)
    _require_write_authorization(authorization, "save_memory_with_replacements", request)
    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        replay, prior_id = _prior_receipt(connection, authorization,
                                          "save_memory_with_replacements")
        if replay:
            connection.commit()
            return prior_id
        cursor = connection.cursor()
        old_rows = []
        for memory_id in replace_ids:
            old_values = _fetch_memory_snapshot(cursor, memory_id)
            if old_values is None:
                raise LookupError("A memory selected for replacement no longer exists.")
            old_rows.append((memory_id, old_values))
        for memory_id, old_values in old_rows:
            new_values = dict(old_values, status=encrypt_value("past"))
            _append_memory_history(cursor, memory_id, old_values, new_values,
                                   authorization.request_id)
            cursor.execute("UPDATE memories SET status = ? WHERE id = ?",
                           (new_values["status"], memory_id))
        embedding_data = json.dumps(embedding) if embedding is not None else None
        cursor.execute("""
            INSERT INTO memories (
                category, content, embedding, memory_type, subject, status,
                attribute, value, source, request_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (encrypt_value(category), encrypt_value(content),
              encrypt_value(embedding_data), encrypt_value(memory_type),
              encrypt_value(subject), encrypt_value(status), encrypt_value(attribute),
              encrypt_value(value), encrypt_value(source), authorization.request_id))
        memory_id = cursor.lastrowid
        _record_receipt(connection, authorization,
                        "save_memory_with_replacements", memory_id)
        _commit_authorized_write(connection, authorization,
                                 "save_memory_with_replacements", memory_id)
        return memory_id
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


# ==========================================
# MEMORY RETRIEVAL
# ==========================================

_SENSITIVE_SQL_CLAUSE = "COALESCE(sensitivity, 'normal') NOT IN ('sensitive', 'restricted')"
# Unforgeable module-private capability passed only after the trusted service
# boundary has consumed and audited a real AuthorizationGrant once.
_PREVERIFIED_SENSITIVE_READ = object()


def _resolve_sensitive_read_permission(
    authorization,
    *,
    scope="sensitive_memory_read_all",
    resource_id=None,
    request_payload=None,
    expected_request_id=None,
    expected_policy_version=None,
):
    if authorization is None:
        return False
    if authorization is _PREVERIFIED_SENSITIVE_READ:
        return True
    request = request_payload if request_payload is not None else {"scope": scope}
    ok = consume_memory_write_grant(
        authorization,
        "read_sensitive_memory",
        request,
        resource_id=resource_id,
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )
    if not ok:
        try:
            record_security_event(
                "sensitive_memory_read_denied",
                operation="read_sensitive_memory",
                request_id=getattr(authorization, "request_id", None),
                grant_id=getattr(authorization, "grant_id", None),
                decision="denied",
                reason_code="invalid_expired_reused_or_mismatched_grant",
                source=getattr(authorization, "source", "memory_database"),
            )
        except Exception:
            pass
        raise PermissionError(
            "A valid, single-use authorization grant is required to read sensitive memories."
        )
    # Fail closed if mandatory audit write fails.
    record_security_event(
        "sensitive_memory_read_granted",
        operation="read_sensitive_memory",
        request_id=authorization.request_id,
        grant_id=authorization.grant_id,
        decision="approved",
        source=authorization.source,
        policy_version=authorization.policy_version,
    )
    return True


def get_memories(*, sensitive_access_authorization=None, limit=None):
    allow_sensitive = _resolve_sensitive_read_permission(
        sensitive_access_authorization, scope="sensitive_memory_read_all"
    )
    connection = connect_db()

    try:

        cursor = connection.cursor()
        cols = _table_columns(connection, "memories")
        clauses, params = [], []
        if "sensitivity" in cols and not allow_sensitive:
            clauses.append(_SENSITIVE_SQL_CLAUSE)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = " LIMIT ?"
            params.append(max(1, int(limit)))

        cursor.execute(f"""
            SELECT
                id,
                category,
                content,
                created_at,
                embedding
            FROM memories
            {where}
            ORDER BY id{limit_sql}
        """, tuple(params))

        records = cursor.fetchall()

    finally:

        connection.close()

    memories = []

    for record in records:

        memory_id, category, content, created_at, embedding = record

        memories.append((
            memory_id,
            decrypt_value(category),
            decrypt_value(content),
            created_at,
            decrypt_value(embedding)
        ))

    return memories


def get_structured_memories(
    *,
    project_id=UNSET,
    include_unscoped_with_project=False,
    limit=None,
    sensitive_access_authorization=None,
    expected_request_id=None,
    expected_policy_version=None,
):
    allow_sensitive = _resolve_sensitive_read_permission(
        sensitive_access_authorization,
        scope="sensitive_memory_read_all",
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )
    connection = connect_db()

    try:

        cursor = connection.cursor()
        cols = _table_columns(connection, "memories")
        has_v3 = "updated_at" in cols and "sensitivity" in cols
        clauses, params = [], []
        if has_v3 and not allow_sensitive:
            clauses.append(_SENSITIVE_SQL_CLAUSE)
        if has_v3 and project_id is not UNSET:
            if project_id is None:
                clauses.append("project_id IS NULL")
            elif include_unscoped_with_project:
                clauses.append("(project_id = ? OR project_id IS NULL)")
                params.append(str(project_id))
            else:
                clauses.append("project_id = ?")
                params.append(str(project_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = " LIMIT ?"
            params.append(max(1, int(limit)))

        if has_v3:
            cursor.execute(f"""
                SELECT
                    id, category, content, created_at, embedding,
                    memory_type, subject, status, attribute, value, source,
                    updated_at, confidence, valid_from, valid_until,
                    sensitivity, embedding_model, embedding_dim, project_id, tags
                FROM memories
                {where}
                ORDER BY id{limit_sql}
            """, tuple(params))
        else:
            cursor.execute(f"""
                SELECT
                    id,
                    category,
                    content,
                    created_at,
                    embedding,
                    memory_type,
                    subject,
                    status,
                    attribute,
                    value,
                    source
                FROM memories
                ORDER BY id{limit_sql}
            """, tuple(params))

        records = cursor.fetchall()

    finally:

        connection.close()

    memories = []

    for record in records:
        item = {
            "id": record[0],
            "category": decrypt_value(record[1]),
            "content": decrypt_value(record[2]),
            "created_at": record[3],
            "embedding": decrypt_value(record[4]),
            "memory_type": decrypt_value(record[5]),
            "subject": decrypt_value(record[6]),
            "status": decrypt_value(record[7]),
            "attribute": decrypt_value(record[8]),
            "value": decrypt_value(record[9]),
            "source": decrypt_value(record[10]),
        }
        if has_v3:
            raw_tags = decrypt_value(record[19])
            try:
                parsed_tags = json.loads(raw_tags) if raw_tags else []
            except (TypeError, ValueError, json.JSONDecodeError):
                parsed_tags = []
            item.update({
                "updated_at": record[11],
                "confidence": record[12],
                "valid_from": record[13],
                "valid_until": record[14],
                "sensitivity": record[15] or "normal",
                "embedding_model": record[16],
                "embedding_dim": record[17],
                "project_id": record[18],
                "tags": parsed_tags if isinstance(parsed_tags, list) else [],
            })
        memories.append(item)

    return memories


# ==========================================
# STRUCTURED METADATA UPDATE
# ==========================================

def update_memory_metadata(
    memory_id,
    memory_type,
    subject,
    status,
    *,
    authorization=None
):

    _require_write_authorization(
        authorization, "update_memory_metadata",
        dict(memory_id=memory_id, memory_type=memory_type, subject=subject, status=status),
    )

    connection = _connect_db()

    try:

        connection.execute("BEGIN IMMEDIATE")
        replay, _ = _prior_receipt(connection, authorization, "update_memory_metadata")
        if replay:
            connection.commit()
            return True

        cursor = connection.cursor()
        old_values = _fetch_memory_snapshot(cursor, memory_id)
        if old_values is None:
            connection.rollback()
            return False
        new_values = dict(old_values)
        new_values.update(memory_type=encrypt_value(memory_type),
                          subject=encrypt_value(subject), status=encrypt_value(status))
        _append_memory_history(cursor, memory_id, old_values, new_values,
                               authorization.request_id)
        cursor.execute("""
            UPDATE memories SET memory_type = ?, subject = ?, status = ? WHERE id = ?
        """, (new_values["memory_type"], new_values["subject"],
              new_values["status"], memory_id))
        _record_receipt(connection, authorization, "update_memory_metadata", memory_id)
        _commit_authorized_write(connection, authorization,
                                 "update_memory_metadata", memory_id)

        return True

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


def update_memory_statuses(updates, *, authorization=None):
    updates = tuple((int(memory_id), status) for memory_id, status in updates)
    request = {"updates": updates}
    _require_write_authorization(authorization, "update_memory_statuses", request)
    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        replay, _ = _prior_receipt(connection, authorization, "update_memory_statuses")
        if replay:
            connection.commit()
            return True
        cursor = connection.cursor()
        snapshots = []
        for memory_id, status in updates:
            old_values = _fetch_memory_snapshot(cursor, memory_id)
            if old_values is None:
                raise LookupError("A memory selected for status update no longer exists.")
            new_values = dict(old_values, status=encrypt_value(status))
            snapshots.append((memory_id, old_values, new_values))
        has_updated_at = "updated_at" in _table_columns(connection, "memories")
        now_iso = None
        if has_updated_at:
            from memory.v2.schema_v3 import utc_now_iso
            now_iso = utc_now_iso()
        for memory_id, old_values, new_values in snapshots:
            _append_memory_history(cursor, memory_id, old_values, new_values,
                                   authorization.request_id)
            if has_updated_at:
                cursor.execute("UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                               (new_values["status"], now_iso, memory_id))
            else:
                cursor.execute("UPDATE memories SET status = ? WHERE id = ?",
                               (new_values["status"], memory_id))
        _record_receipt(connection, authorization, "update_memory_statuses", None)
        _commit_authorized_write(connection, authorization, "update_memory_statuses", None)
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


# ==========================================
# MEMORY SEARCH
# ==========================================

def search_memories(keyword):

    keyword = keyword.lower()

    memories = get_memories()

    return [
        memory
        for memory in memories
        if (
            keyword in (memory[1] or "").lower()
            or keyword in (memory[2] or "").lower()
        )
    ]


# ==========================================
# SEMANTIC MEMORY SUPPORT
# ==========================================

def get_memories_without_embeddings():

    memories = get_memories()

    return [
        (memory[0], memory[2])
        for memory in memories
        if not is_valid_embedding(memory[4])
    ]


def update_memory_embedding(memory_id, embedding, *, authorization=None):

    _require_write_authorization(
        authorization, "update_memory_embedding",
        dict(memory_id=memory_id, embedding=embedding),
    )

    connection = _connect_db()

    try:

        connection.execute("BEGIN IMMEDIATE")
        replay, _ = _prior_receipt(connection, authorization, "update_memory_embedding")
        if replay:
            connection.commit()
            return True

        cursor = connection.cursor()

        embedding_data = json.dumps(embedding)

        encrypted_embedding = encrypt_value(embedding_data)

        cursor.execute("""
            UPDATE memories
            SET embedding = ?
            WHERE id = ?
        """, (
            encrypted_embedding,
            memory_id
        ))

        updated = cursor.rowcount > 0
        if updated:
            _record_receipt(connection, authorization, "update_memory_embedding", memory_id)
            _commit_authorized_write(connection, authorization,
                                     "update_memory_embedding", memory_id)
        else:
            connection.rollback()
        return updated

    finally:

        connection.close()


# ==========================================
# MEMORY UPDATE WITH HISTORY
# ==========================================

def update_memory_with_history(
    memory_id,
    new_category,
    new_content,
    new_embedding,
    memory_type=None,
    subject=None,
    status=None,
    *,
    attribute=UNSET,
    value=UNSET,
    source=UNSET,
    authorization=None
):

    request = dict(
        memory_id=memory_id,
        new_category=new_category,
        new_content=new_content,
        new_embedding=new_embedding,
        memory_type=memory_type,
        subject=subject,
        status=status,
    )
    if attribute is not UNSET:
        request["attribute"] = attribute
    if value is not UNSET:
        request["value"] = value
    if source is not UNSET:
        request["source"] = source

    _require_write_authorization(
        authorization, "update_memory_with_history", request,
    )

    connection = _connect_db()

    try:

        connection.execute("BEGIN IMMEDIATE")
        replay, _ = _prior_receipt(connection, authorization, "update_memory_with_history")
        if replay:
            connection.commit()
            return True

        cursor = connection.cursor()

        old_values = _fetch_memory_snapshot(cursor, memory_id)
        if old_values is None:
            connection.rollback()
            return False
        encrypted_new_category = encrypt_value(new_category)
        encrypted_new_content = encrypt_value(new_content)
        encrypted_new_embedding = encrypt_value(json.dumps(new_embedding))
        encrypted_new_type = encrypt_value(memory_type)
        encrypted_new_subject = encrypt_value(subject)
        encrypted_new_status = encrypt_value(status)

        encrypted_new_attribute = (
            old_values["attribute"] if attribute is UNSET else encrypt_value(attribute)
        )
        encrypted_new_value = (
            old_values["value"] if value is UNSET else encrypt_value(value)
        )
        encrypted_new_source = (
            old_values["source"] if source is UNSET else encrypt_value(source)
        )

        new_values = dict(old_values)
        new_values.update(
            category=encrypted_new_category,
            content=encrypted_new_content,
            embedding=encrypted_new_embedding,
            memory_type=encrypted_new_type,
            subject=encrypted_new_subject,
            status=encrypted_new_status,
            attribute=encrypted_new_attribute,
            value=encrypted_new_value,
            source=encrypted_new_source,
        )
        _append_memory_history(cursor, memory_id, old_values, new_values,
                               authorization.request_id)

        cursor.execute("""
            UPDATE memories
            SET category = ?,
                content = ?,
                embedding = ?,
                memory_type = ?,
                subject = ?,
                status = ?,
                attribute = ?,
                value = ?,
                source = ?
            WHERE id = ?
        """, (
            encrypted_new_category,
            encrypted_new_content,
            encrypted_new_embedding,
            encrypted_new_type,
            encrypted_new_subject,
            encrypted_new_status,
            encrypted_new_attribute,
            encrypted_new_value,
            encrypted_new_source,
            memory_id
        ))

        _record_receipt(connection, authorization, "update_memory_with_history", memory_id)
        _commit_authorized_write(connection, authorization,
                                 "update_memory_with_history", memory_id)

        return True

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# ==========================================
# MEMORY HISTORY RETRIEVAL
# ==========================================

_SAFE_SENSITIVITY_VALUES = frozenset({"normal", "low"})


def get_memory_history(
    memory_id,
    *,
    sensitive_access_authorization=None,
    expected_request_id=None,
    expected_policy_version=None,
):
    mid = int(memory_id)
    allow_sensitive = _resolve_sensitive_read_permission(
        sensitive_access_authorization,
        resource_id=mid,
        request_payload={"memory_id": mid, "scope": "sensitive_memory_history_read"},
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )

    connection = connect_db()

    try:

        cursor = connection.cursor()
        mem_cols = _table_columns(connection, "memories")
        hist_cols = _table_columns(connection, "memory_history")
        has_mem_sens = "sensitivity" in mem_cols
        has_hist_sens = "old_sensitivity" in hist_cols and "new_sensitivity" in hist_cols

        # Fail closed conservatively whenever sensitivity cannot be established:
        # - Legacy v0/v2 schemas lacking sensitivity columns
        # - Partially migrated schemas lacking old_sensitivity/new_sensitivity
        # - Missing/deleted/purged parent records
        # - Non-normal or malformed parent sensitivity metadata
        if not allow_sensitive:
            if not has_mem_sens or not has_hist_sens:
                return []
            parent = cursor.execute(
                "SELECT sensitivity FROM memories WHERE id = ?", (mid,)
            ).fetchone()
            if parent is None:
                return []
            parent_sens = parent[0]
            if (
                not isinstance(parent_sens, str)
                or parent_sens.strip().casefold() not in _SAFE_SENSITIVITY_VALUES
            ):
                return []

        sens_select = (
            ", old_sensitivity, new_sensitivity" if has_hist_sens else ""
        )
        sens_where = (
            " AND LOWER(COALESCE(old_sensitivity, '')) IN ('normal', 'low')"
            " AND LOWER(COALESCE(new_sensitivity, '')) IN ('normal', 'low')"
            if (has_hist_sens and not allow_sensitive)
            else ""
        )

        cursor.execute(f"""
            SELECT
                id,
                memory_id,
                old_category,
                old_content,
                new_category,
                new_content,
                changed_at,
                old_memory_type,
                old_subject,
                old_status,
                new_memory_type,
                new_subject,
                new_status,
                old_embedding,
                new_embedding,
                old_attribute,
                old_value,
                old_source,
                new_attribute,
                new_value,
                new_source,
                request_id{sens_select}
            FROM memory_history
            WHERE memory_id = ?{sens_where}
            ORDER BY id DESC
        """, (mid,))

        records = cursor.fetchall()

    finally:

        connection.close()

    history = []

    for record in records:
        entry = {
            "history_id": record[0],
            "memory_id": record[1],
            "old_category": decrypt_value(record[2]),
            "old_content": decrypt_value(record[3]),
            "new_category": decrypt_value(record[4]),
            "new_content": decrypt_value(record[5]),
            "changed_at": record[6],

            "old_memory_type": decrypt_value(record[7]),
            "old_subject": decrypt_value(record[8]),
            "old_status": decrypt_value(record[9]),

            "new_memory_type": decrypt_value(record[10]),
            "new_subject": decrypt_value(record[11]),
            "new_status": decrypt_value(record[12]),
            "old_embedding": decrypt_value(record[13]),
            "new_embedding": decrypt_value(record[14]),
            "old_attribute": decrypt_value(record[15]),
            "old_value": decrypt_value(record[16]),
            "old_source": decrypt_value(record[17]),
            "new_attribute": decrypt_value(record[18]),
            "new_value": decrypt_value(record[19]),
            "new_source": decrypt_value(record[20]),
            "request_id": record[21]
        }
        if has_hist_sens:
            entry["old_sensitivity"] = record[22]
            entry["new_sensitivity"] = record[23]
        history.append(entry)

    return history


# ==========================================
# MEMORY DELETION
# ==========================================

def _delete_entity_links(cursor, tables, entity_type, entity_id):
    if "memory_links" not in tables:
        return
    eid = str(entity_id)
    cursor.execute(
        "DELETE FROM memory_links "
        "WHERE (source_type = ? AND source_id = ?) "
        "   OR (target_type = ? AND target_id = ?)",
        (entity_type, eid, entity_type, eid),
    )


def soft_delete_memory(memory_id, *, authorization=None):
    """Mark a memory ``soft_deleted`` while preserving history and provenance."""
    memory_id = int(memory_id)
    request = {"memory_id": memory_id}
    _require_write_authorization(authorization, "soft_delete_memory", request)
    from memory.v2.schema_v3 import utc_now_iso

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        replay, prior_flag = _prior_receipt(connection, authorization, "soft_delete_memory")
        if replay:
            connection.commit()
            return bool(prior_flag)
        cursor = connection.cursor()
        old_values = _fetch_memory_snapshot(cursor, memory_id)
        if old_values is None:
            connection.rollback()
            return False
        new_values = dict(old_values, status=encrypt_value("soft_deleted"))
        _append_memory_history(cursor, memory_id, old_values, new_values, authorization.request_id)
        if "updated_at" in _table_columns(connection, "memories"):
            cursor.execute(
                "UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                (new_values["status"], utc_now_iso(), memory_id),
            )
        else:
            cursor.execute(
                "UPDATE memories SET status = ? WHERE id = ?",
                (new_values["status"], memory_id),
            )
        _record_receipt(connection, authorization, "soft_delete_memory", 1)
        _commit_authorized_write(connection, authorization, "soft_delete_memory", memory_id)
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


_RESTORABLE_STATUSES = frozenset({"soft_deleted", "archived", "past", "superseded"})


def restore_memory(memory_id, *, authorization=None):
    """Restore a soft-deleted/archived/superseded memory back to ``current``.

    Requires explicit single-use authorization bound to ``memory_id`` and
    preserves full history including sensitivity metadata.
    """
    mid = int(memory_id)
    request = {"memory_id": mid}
    _require_write_authorization(
        authorization, "restore_memory", request, resource_id=mid
    )
    from memory.v2.schema_v3 import utc_now_iso

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        replay, prior_flag = _prior_receipt(connection, authorization, "restore_memory")
        if replay:
            connection.commit()
            return bool(prior_flag)
        cursor = connection.cursor()
        old_values = _fetch_memory_snapshot(cursor, mid)
        if old_values is None:
            connection.rollback()
            return False
        cur_status = (decrypt_value(old_values["status"]) or "").strip().casefold()
        if cur_status not in _RESTORABLE_STATUSES:
            connection.rollback()
            return False
        new_values = dict(old_values, status=encrypt_value("current"))
        _append_memory_history(cursor, mid, old_values, new_values, authorization.request_id)
        if "updated_at" in _table_columns(connection, "memories"):
            cursor.execute(
                "UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                (new_values["status"], utc_now_iso(), mid),
            )
        else:
            cursor.execute(
                "UPDATE memories SET status = ? WHERE id = ?",
                (new_values["status"], mid),
            )
        _record_receipt(connection, authorization, "restore_memory", 1)
        _commit_authorized_write(connection, authorization, "restore_memory", mid)
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def resolve_memory_conflict(keep_id, supersede_ids, *, authorization=None):
    """Atomically resolve a conflict between active memories in ONE transaction.

    Marks each ID in ``supersede_ids`` as ``superseded``, records history
    (preserving sensitivity), and creates ``supersedes`` links from ``keep_id``
    to each superseded ID. Rolls back completely on any error.
    """
    keep_mid = int(keep_id)
    sup_mids = tuple(dict.fromkeys(int(x) for x in supersede_ids if int(x) != keep_mid))
    if not sup_mids:
        raise ValueError("At least one distinct memory ID to supersede is required.")
    request = {"keep_id": keep_mid, "supersede_ids": sup_mids}
    _require_write_authorization(
        authorization, "resolve_memory_conflict", request, resource_id=keep_mid
    )
    from memory.v2.schema_v3 import utc_now_iso

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        replay, prior_count = _prior_receipt(connection, authorization, "resolve_memory_conflict")
        if replay:
            connection.commit()
            return {"keep_id": keep_mid, "superseded": list(sup_mids), "links": [], "replayed": True}

        cursor = connection.cursor()
        has_updated_at = "updated_at" in _table_columns(connection, "memories")
        has_links = _table_exists(connection, "memory_links")
        now_iso = utc_now_iso()

        keep_snap = _fetch_memory_snapshot(cursor, keep_mid)
        if keep_snap is None:
            raise LookupError(f"Memory to keep does not exist: {keep_mid}")
        keep_status = (decrypt_value(keep_snap["status"]) or "current").strip().casefold()
        if keep_status in _RESTORABLE_STATUSES:
            raise RuntimeError(f"Memory to keep ({keep_mid}) is not active (status={keep_status}).")

        sup_snaps = []
        for sid in sup_mids:
            snap = _fetch_memory_snapshot(cursor, sid)
            if snap is None:
                raise LookupError(f"Conflicting memory does not exist: {sid}")
            st = (decrypt_value(snap["status"]) or "current").strip().casefold()
            if st in _RESTORABLE_STATUSES:
                raise RuntimeError(f"Conflicting memory ({sid}) is already non-active (status={st}).")
            sup_snaps.append((sid, snap))

        links_created = []
        for sid, old_snap in sup_snaps:
            new_snap = dict(old_snap, status=encrypt_value("superseded"))
            _append_memory_history(cursor, sid, old_snap, new_snap, authorization.request_id)
            if has_updated_at:
                cursor.execute(
                    "UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                    (new_snap["status"], now_iso, sid),
                )
            else:
                cursor.execute(
                    "UPDATE memories SET status = ? WHERE id = ?",
                    (new_snap["status"], sid),
                )
            if has_links:
                prov_enc = encrypt_value(json.dumps(
                    {"resolution": "user_selected", "request_id": authorization.request_id},
                    ensure_ascii=False, sort_keys=True,
                ))
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO memory_links
                        (source_type, source_id, target_type, target_id, relation_type,
                         provenance, confidence, created_at, status, request_id)
                    VALUES ('memory', ?, 'memory', ?, 'supersedes', ?, 1.0, ?, 'active', ?)
                    """,
                    (str(keep_mid), str(sid), prov_enc, now_iso, authorization.request_id),
                )
                if cursor.lastrowid:
                    links_created.append(cursor.lastrowid)

        _record_receipt(connection, authorization, "resolve_memory_conflict", len(sup_mids))
        _commit_authorized_write(connection, authorization, "resolve_memory_conflict", keep_mid)
        return {
            "keep_id": keep_mid,
            "superseded": list(sup_mids),
            "links": links_created,
            "replayed": False,
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def purge_memory(memory_id, *, authorization=None):
    """Permanently remove a memory, its history, links, and any archived copy."""

    _require_write_authorization(
        authorization, "purge_memory", {"memory_id": memory_id},
    )

    connection = _connect_db()

    try:
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("BEGIN IMMEDIATE")
        replay, prior_count = _prior_receipt(connection, authorization, "purge_memory")
        if replay:
            connection.commit()
            return bool(prior_count)
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        deleted = connection.execute("DELETE FROM memories WHERE id = ?",
                                     (memory_id,)).rowcount
        connection.execute("DELETE FROM memory_history WHERE memory_id = ?", (memory_id,))
        _delete_entity_links(connection.cursor(), tables, "memory", memory_id)
        if "memory_archive" in tables:
            deleted += connection.execute(
                "DELETE FROM memory_archive WHERE original_memory_id = ?", (memory_id,)
            ).rowcount
        _record_receipt(connection, authorization, "purge_memory", deleted)
        _commit_authorized_write(connection, authorization, "purge_memory", memory_id)
        return deleted > 0
    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def purge_memories(memory_ids, *, authorization=None):
    memory_ids = tuple(dict.fromkeys(int(memory_id) for memory_id in memory_ids))
    request = {"memory_ids": memory_ids}
    _require_write_authorization(authorization, "purge_memories", request)
    connection = _connect_db()
    try:
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("BEGIN IMMEDIATE")
        replay, prior_count = _prior_receipt(connection, authorization, "purge_memories")
        if replay:
            connection.commit()
            return bool(prior_count)
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        cursor = connection.cursor()
        total = 0
        for memory_id in memory_ids:
            total += cursor.execute("DELETE FROM memories WHERE id = ?",
                                    (memory_id,)).rowcount
            cursor.execute("DELETE FROM memory_history WHERE memory_id = ?",
                           (memory_id,))
            _delete_entity_links(cursor, tables, "memory", memory_id)
            if "memory_archive" in tables:
                cursor.execute("DELETE FROM memory_archive WHERE original_memory_id = ?",
                               (memory_id,))
        _record_receipt(connection, authorization, "purge_memories", total)
        _commit_authorized_write(connection, authorization, "purge_memories", None)
        return total > 0
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_memory(memory_id, *, authorization=None):

    _require_write_authorization(
        authorization, "delete_memory", {"memory_id": memory_id},
    )

    connection = _connect_db()

    try:

        connection.execute("BEGIN IMMEDIATE")
        replay, prior_id = _prior_receipt(connection, authorization, "delete_memory")
        if replay:
            connection.commit()
            return bool(prior_id)

        cursor = connection.cursor()

        cursor.execute("""
            DELETE FROM memories
            WHERE id = ?
        """, (memory_id,))

        deleted = cursor.rowcount > 0

        _record_receipt(connection, authorization, "delete_memory", int(deleted))
        _commit_authorized_write(connection, authorization, "delete_memory", memory_id)
        return deleted

    except Exception:
        connection.rollback()
        raise

    finally:

        connection.close()


# ==========================================
# MEMORY 2.0: PROJECTS, EPISODES & LINKS
# ==========================================

def has_v3_schema():
    """Return True if Schema v3 tables (projects, episodes, memory_links) exist."""
    connection = connect_db()
    try:
        return (
            _table_exists(connection, "projects")
            and _table_exists(connection, "episodes")
            and _table_exists(connection, "memory_links")
        )
    finally:
        connection.close()


def _ensure_v3_table(connection, table_name):
    if not _table_exists(connection, table_name):
        raise RuntimeError(
            f"Schema v3 table '{table_name}' does not exist. Run migrate_to_v3() first."
        )


def _validate_entity_exists(cursor, tables, entity_type, entity_id):
    if entity_type == "task_run":
        if not str(entity_id).strip():
            raise ValueError("task_run link target/source id cannot be empty.")
        return
    if entity_type == "memory":
        if not cursor.execute("SELECT 1 FROM memories WHERE id = ?", (int(entity_id),)).fetchone():
            raise LookupError(f"Referenced memory does not exist: {entity_id}")
        return
    if entity_type == "episode":
        if "episodes" not in tables or not cursor.execute(
            "SELECT 1 FROM episodes WHERE episode_id = ?", (str(entity_id),)
        ).fetchone():
            raise LookupError(f"Referenced episode does not exist: {entity_id}")
        return
    if entity_type == "project":
        if "projects" not in tables or not cursor.execute(
            "SELECT 1 FROM projects WHERE project_id = ?", (str(entity_id),)
        ).fetchone():
            raise LookupError(f"Referenced project does not exist: {entity_id}")
        return
    raise ValueError(f"Unsupported entity type: {entity_type!r}")


def _record_receipt_text(connection, authorization, operation, result_text):
    # memory_write_receipts.result_id is INTEGER; store row hash-safe numeric marker
    # while keeping exact entity id in audit logs.
    connection.execute(
        "INSERT INTO memory_write_receipts (request_id, operation, result_id) "
        "VALUES (?, ?, ?)",
        (authorization.request_id, operation, 1 if result_text is not None else 0),
    )


def save_project(
    name,
    description=None,
    *,
    status="active",
    metadata=None,
    project_id=None,
    authorization=None,
):
    from memory.v2.schema_v3 import PROJECT_STATUSES, keyed_digest, utc_now_iso

    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Project name cannot be empty.")
    status = (status or "active").strip().casefold()
    if status not in PROJECT_STATUSES:
        raise ValueError(f"Invalid project status: {status!r}")
    meta = dict(metadata or {}) if metadata is not None else {}
    request = {
        "name": clean_name,
        "description": description,
        "status": status,
        "metadata": meta,
        "project_id": project_id,
    }
    _require_write_authorization(
        authorization, "save_project", request, resource_id=project_id
    )
    pid = str(project_id or f"proj_{uuid4().hex[:12]}")
    name_hash = keyed_digest("project_name", clean_name)
    now = utc_now_iso()

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "projects")
        replay, _ = _prior_receipt(connection, authorization, "save_project")
        if replay:
            existing = connection.execute(
                "SELECT project_id FROM projects WHERE request_id = ?",
                (authorization.request_id,),
            ).fetchone()
            connection.commit()
            return existing[0] if existing else pid
        if connection.execute(
            "SELECT 1 FROM projects WHERE name_hash = ?", (name_hash,)
        ).fetchone():
            raise ValueError(f"A project with name '{clean_name}' already exists.")
        connection.execute(
            """
            INSERT INTO projects
                (project_id, name, name_hash, description, status,
                 created_at, updated_at, metadata, request_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                encrypt_value(clean_name),
                name_hash,
                encrypt_value(description),
                status,
                now,
                now,
                encrypt_value(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
                authorization.request_id,
            ),
        )
        _record_receipt_text(connection, authorization, "save_project", pid)
        _commit_authorized_write(connection, authorization, "save_project", pid)
        return pid
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_projects(*, status=None):
    connection = connect_db()
    try:
        if not _table_exists(connection, "projects"):
            return []
        if status is not None:
            rows = connection.execute(
                "SELECT project_id, name, description, status, created_at, updated_at, metadata, request_id "
                "FROM projects WHERE status = ? ORDER BY created_at, project_id",
                (status,),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT project_id, name, description, status, created_at, updated_at, metadata, request_id "
                "FROM projects ORDER BY created_at, project_id"
            ).fetchall()
    finally:
        connection.close()

    projects = []
    for row in rows:
        raw_meta = decrypt_value(row[6])
        try:
            meta = json.loads(raw_meta) if raw_meta else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            meta = {}
        projects.append({
            "project_id": row[0],
            "name": decrypt_value(row[1]),
            "description": decrypt_value(row[2]),
            "status": row[3],
            "created_at": row[4],
            "updated_at": row[5],
            "metadata": meta if isinstance(meta, dict) else {},
            "request_id": row[7],
        })
    return projects


def update_project(
    project_id,
    *,
    name=UNSET,
    description=UNSET,
    status=UNSET,
    metadata=UNSET,
    authorization=None,
):
    from memory.v2.schema_v3 import PROJECT_STATUSES, keyed_digest, utc_now_iso

    request = {"project_id": str(project_id)}
    if name is not UNSET:
        request["name"] = name
    if description is not UNSET:
        request["description"] = description
    if status is not UNSET:
        request["status"] = status
    if metadata is not UNSET:
        request["metadata"] = metadata
    _require_write_authorization(
        authorization, "update_project", request, resource_id=str(project_id)
    )

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "projects")
        replay, _ = _prior_receipt(connection, authorization, "update_project")
        if replay:
            connection.commit()
            return True
        row = connection.execute(
            "SELECT name, name_hash, description, status, metadata FROM projects WHERE project_id = ?",
            (str(project_id),),
        ).fetchone()
        if row is None:
            connection.rollback()
            return False
        new_name_enc, new_hash, new_desc_enc, new_status, new_meta_enc = row
        if name is not UNSET:
            clean_name = (name or "").strip()
            if not clean_name:
                raise ValueError("Project name cannot be empty.")
            new_name_enc = encrypt_value(clean_name)
            new_hash = keyed_digest("project_name", clean_name)
        if description is not UNSET:
            new_desc_enc = encrypt_value(description)
        if status is not UNSET:
            clean_status = (status or "").strip().casefold()
            if clean_status not in PROJECT_STATUSES:
                raise ValueError(f"Invalid project status: {status!r}")
            new_status = clean_status
        if metadata is not UNSET:
            new_meta_enc = encrypt_value(json.dumps(dict(metadata or {}), ensure_ascii=False, sort_keys=True))
        connection.execute(
            """
            UPDATE projects
            SET name = ?, name_hash = ?, description = ?, status = ?,
                metadata = ?, updated_at = ?, request_id = ?
            WHERE project_id = ?
            """,
            (new_name_enc, new_hash, new_desc_enc, new_status,
             new_meta_enc, utc_now_iso(), authorization.request_id, str(project_id)),
        )
        _record_receipt_text(connection, authorization, "update_project", str(project_id))
        _commit_authorized_write(connection, authorization, "update_project", str(project_id))
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def purge_project(
    project_id,
    *,
    cascade_memories=False,
    cascade_episodes=False,
    authorization=None,
):
    pid = str(project_id)
    request = {
        "project_id": pid,
        "cascade_memories": bool(cascade_memories),
        "cascade_episodes": bool(cascade_episodes),
    }
    _require_write_authorization(
        authorization, "purge_project", request, resource_id=pid
    )
    connection = _connect_db()
    try:
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "projects")
        replay, prior_count = _prior_receipt(connection, authorization, "purge_project")
        if replay:
            connection.commit()
            return bool(prior_count)
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        cursor = connection.cursor()
        if cascade_memories and "project_id" in _table_columns(connection, "memories"):
            mem_ids = [
                r[0] for r in cursor.execute("SELECT id FROM memories WHERE project_id = ?", (pid,)).fetchall()
            ]
            for mid in mem_ids:
                cursor.execute("DELETE FROM memories WHERE id = ?", (mid,))
                cursor.execute("DELETE FROM memory_history WHERE memory_id = ?", (mid,))
                _delete_entity_links(cursor, tables, "memory", mid)
                if "memory_archive" in tables:
                    cursor.execute("DELETE FROM memory_archive WHERE original_memory_id = ?", (mid,))
        elif "project_id" in _table_columns(connection, "memories"):
            cursor.execute("UPDATE memories SET project_id = NULL WHERE project_id = ?", (pid,))

        if cascade_episodes and "episodes" in tables:
            ep_ids = [
                r[0] for r in cursor.execute("SELECT episode_id FROM episodes WHERE project_id = ?", (pid,)).fetchall()
            ]
            for eid in ep_ids:
                cursor.execute("DELETE FROM episodes WHERE episode_id = ?", (eid,))
                _delete_entity_links(cursor, tables, "episode", eid)
        elif "episodes" in tables:
            cursor.execute("UPDATE episodes SET project_id = NULL WHERE project_id = ?", (pid,))

        _delete_entity_links(cursor, tables, "project", pid)
        deleted = cursor.execute("DELETE FROM projects WHERE project_id = ?", (pid,)).rowcount
        _record_receipt(connection, authorization, "purge_project", deleted)
        _commit_authorized_write(connection, authorization, "purge_project", pid)
        return deleted > 0
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def save_episode(
    summary,
    event_type,
    *,
    source="user_approved",
    confidence=0.7,
    sensitivity="normal",
    project_id=None,
    task_run_id=None,
    provenance=None,
    dedup_key_basis=None,
    episode_id=None,
    authorization=None,
):
    from memory.v2.episodes import EpisodeProposal, validate_episode_proposal
    from memory.v2.schema_v3 import keyed_digest, utc_now_iso

    proposal = validate_episode_proposal(
        EpisodeProposal(
            summary=summary,
            event_type=event_type,
            source=source,
            confidence=confidence,
            sensitivity=sensitivity,
            project_id=project_id,
            task_run_id=task_run_id,
            provenance=dict(provenance or {}),
            dedup_key_basis=dedup_key_basis or "",
        )
    )
    request = proposal.to_request_dict()
    _require_write_authorization(
        authorization, "save_episode", request, resource_id=episode_id
    )
    eid = str(episode_id or f"ep_{uuid4().hex[:12]}")
    dedup_key = keyed_digest("episode", proposal.dedup_key_basis)
    now = utc_now_iso()
    prov_payload = dict(proposal.provenance)
    prov_payload.setdefault("request_id", authorization.request_id)
    prov_payload.setdefault("source", authorization.source)

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "episodes")
        replay, _ = _prior_receipt(connection, authorization, "save_episode")
        if replay:
            existing = connection.execute(
                "SELECT episode_id FROM episodes WHERE request_id = ?",
                (authorization.request_id,),
            ).fetchone()
            connection.commit()
            return existing[0] if existing else eid
        existing_dup = connection.execute(
            "SELECT episode_id FROM episodes WHERE dedup_key = ?", (dedup_key,)
        ).fetchone()
        if existing_dup is not None:
            # Idempotent deduplication: return existing episode without duplicating.
            _record_receipt_text(connection, authorization, "save_episode", existing_dup[0])
            _commit_authorized_write(connection, authorization, "save_episode", existing_dup[0])
            return existing_dup[0]
        if proposal.project_id is not None:
            if not _table_exists(connection, "projects") or not connection.execute(
                "SELECT 1 FROM projects WHERE project_id = ?", (proposal.project_id,)
            ).fetchone():
                raise LookupError(f"Referenced project_id does not exist: {proposal.project_id}")
        connection.execute(
            """
            INSERT INTO episodes
                (episode_id, summary, event_type, source, created_at, updated_at,
                 confidence, sensitivity, project_id, task_run_id, provenance,
                 status, dedup_key, request_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                eid,
                encrypt_value(proposal.summary),
                proposal.event_type,
                proposal.source,
                now,
                now,
                proposal.confidence,
                proposal.sensitivity,
                proposal.project_id,
                proposal.task_run_id,
                encrypt_value(json.dumps(prov_payload, ensure_ascii=False, sort_keys=True)),
                dedup_key,
                authorization.request_id,
            ),
        )
        _record_receipt_text(connection, authorization, "save_episode", eid)
        _commit_authorized_write(connection, authorization, "save_episode", eid)
        return eid
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_episodes(
    *,
    project_id=None,
    task_run_id=None,
    status="active",
    limit=100,
    sensitive_access_authorization=None,
):
    allow_sensitive = _resolve_sensitive_read_permission(
        sensitive_access_authorization, scope="sensitive_memory_read_all"
    )
    connection = connect_db()
    try:
        if not _table_exists(connection, "episodes"):
            return []
        clauses, params = [], []
        if not allow_sensitive:
            clauses.append(_SENSITIVE_SQL_CLAUSE)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(str(project_id))
        if task_run_id is not None:
            clauses.append("task_run_id = ?")
            params.append(str(task_run_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        rows = connection.execute(
            f"SELECT episode_id, summary, event_type, source, created_at, updated_at, "
            f"confidence, sensitivity, project_id, task_run_id, provenance, status, request_id "
            f"FROM episodes {where} ORDER BY created_at DESC, episode_id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    finally:
        connection.close()

    episodes = []
    for row in rows:
        raw_prov = decrypt_value(row[10])
        try:
            prov = json.loads(raw_prov) if raw_prov else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            prov = {}
        episodes.append({
            "episode_id": row[0],
            "summary": decrypt_value(row[1]),
            "event_type": row[2],
            "source": row[3],
            "created_at": row[4],
            "updated_at": row[5],
            "confidence": row[6],
            "sensitivity": row[7],
            "project_id": row[8],
            "task_run_id": row[9],
            "provenance": prov if isinstance(prov, dict) else {},
            "status": row[11],
            "request_id": row[12],
        })
    return episodes


def save_episode_with_task_link(
    summary,
    event_type,
    *,
    source="task_execution",
    confidence=0.8,
    sensitivity="normal",
    project_id=None,
    task_run_id=None,
    provenance=None,
    dedup_key_basis=None,
    episode_id=None,
    authorization=None,
):
    """Atomically save a grounded episode and its task_run/project links in ONE transaction."""
    from memory.v2.episodes import EpisodeProposal, validate_episode_proposal
    from memory.v2.schema_v3 import keyed_digest, utc_now_iso

    prov_in = dict(provenance or {})
    actual_outcome = prov_in.get("task_outcome")
    # Missing outcome for task_outcome events must remain 'unknown', never default to 'success'.
    if event_type == "task_outcome" and actual_outcome is None:
        actual_outcome = "unknown"
        prov_in["task_outcome"] = "unknown"

    proposal = validate_episode_proposal(
        EpisodeProposal(
            summary=summary,
            event_type=event_type,
            source=source,
            confidence=confidence,
            sensitivity=sensitivity,
            project_id=project_id,
            task_run_id=task_run_id,
            provenance=prov_in,
            dedup_key_basis=dedup_key_basis or "",
        ),
        actual_task_outcome=actual_outcome,
    )
    request = {**proposal.to_request_dict(), "atomic_links": True}
    _require_write_authorization(
        authorization, "save_episode_with_links", request, resource_id=episode_id
    )
    eid = str(episode_id or f"ep_{uuid4().hex[:12]}")
    dedup_key = keyed_digest("episode", proposal.dedup_key_basis)
    now = utc_now_iso()
    prov_payload = dict(proposal.provenance)
    prov_payload.setdefault("request_id", authorization.request_id)
    prov_payload.setdefault("source", authorization.source)

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "episodes")
        _ensure_v3_table(connection, "memory_links")
        replay, _ = _prior_receipt(connection, authorization, "save_episode_with_links")
        if replay:
            existing = connection.execute(
                "SELECT episode_id FROM episodes WHERE request_id = ?",
                (authorization.request_id,),
            ).fetchone()
            connection.commit()
            return {"episode_id": existing[0] if existing else eid, "links": [], "replayed": True}

        cursor = connection.cursor()
        if proposal.project_id is not None:
            if not _table_exists(connection, "projects") or not cursor.execute(
                "SELECT 1 FROM projects WHERE project_id = ?", (proposal.project_id,)
            ).fetchone():
                raise LookupError(f"Referenced project_id does not exist: {proposal.project_id}")

        existing_dup = cursor.execute(
            "SELECT episode_id FROM episodes WHERE dedup_key = ?", (dedup_key,)
        ).fetchone()
        if existing_dup is not None:
            eid = existing_dup[0]
        else:
            cursor.execute(
                """
                INSERT INTO episodes
                    (episode_id, summary, event_type, source, created_at, updated_at,
                     confidence, sensitivity, project_id, task_run_id, provenance,
                     status, dedup_key, request_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (
                    eid,
                    encrypt_value(proposal.summary),
                    proposal.event_type,
                    proposal.source,
                    now,
                    now,
                    proposal.confidence,
                    proposal.sensitivity,
                    proposal.project_id,
                    proposal.task_run_id,
                    encrypt_value(json.dumps(prov_payload, ensure_ascii=False, sort_keys=True)),
                    dedup_key,
                    authorization.request_id,
                ),
            )

        links_created = []
        link_specs = []
        if proposal.task_run_id:
            link_specs.append(("task_run", str(proposal.task_run_id), "relates_to_task_run"))
        if proposal.project_id:
            link_specs.append(("project", str(proposal.project_id), "relates_to_project"))
        for target_type, target_id, rel_type in link_specs:
            lprov = encrypt_value(json.dumps(
                {"request_id": authorization.request_id, target_type: target_id},
                ensure_ascii=False, sort_keys=True,
            ))
            cursor.execute(
                """
                INSERT OR IGNORE INTO memory_links
                    (source_type, source_id, target_type, target_id, relation_type,
                     provenance, confidence, created_at, status, request_id)
                VALUES ('episode', ?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (eid, target_type, target_id, rel_type, lprov,
                 proposal.confidence, now, authorization.request_id),
            )
            if cursor.lastrowid:
                links_created.append(cursor.lastrowid)
            else:
                row = cursor.execute(
                    "SELECT link_id FROM memory_links WHERE source_type = 'episode' "
                    "AND source_id = ? AND target_type = ? AND target_id = ? AND relation_type = ?",
                    (eid, target_type, target_id, rel_type),
                ).fetchone()
                if row:
                    links_created.append(row[0])

        _record_receipt_text(connection, authorization, "save_episode_with_links", eid)
        _commit_authorized_write(connection, authorization, "save_episode_with_links", eid)
        return {"episode_id": eid, "links": links_created, "replayed": False}
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def archive_episode(episode_id, *, authorization=None):
    eid = str(episode_id)
    _require_write_authorization(
        authorization, "archive_episode", {"episode_id": eid}, resource_id=eid
    )
    from memory.v2.schema_v3 import utc_now_iso

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "episodes")
        replay, prior = _prior_receipt(connection, authorization, "archive_episode")
        if replay:
            connection.commit()
            return bool(prior)
        changed = connection.execute(
            "UPDATE episodes SET status = 'soft_deleted', updated_at = ?, request_id = ? "
            "WHERE episode_id = ?",
            (utc_now_iso(), authorization.request_id, eid),
        ).rowcount
        _record_receipt(connection, authorization, "archive_episode", changed)
        _commit_authorized_write(connection, authorization, "archive_episode", eid)
        return changed > 0
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def purge_episode(episode_id, *, authorization=None):
    eid = str(episode_id)
    _require_write_authorization(
        authorization, "purge_episode", {"episode_id": eid}, resource_id=eid
    )
    connection = _connect_db()
    try:
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "episodes")
        replay, prior = _prior_receipt(connection, authorization, "purge_episode")
        if replay:
            connection.commit()
            return bool(prior)
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        cursor = connection.cursor()
        deleted = cursor.execute("DELETE FROM episodes WHERE episode_id = ?", (eid,)).rowcount
        _delete_entity_links(cursor, tables, "episode", eid)
        _record_receipt(connection, authorization, "purge_episode", deleted)
        _commit_authorized_write(connection, authorization, "purge_episode", eid)
        return deleted > 0
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def create_memory_link(
    source_type,
    source_id,
    target_type,
    target_id,
    relation_type,
    *,
    provenance=None,
    confidence=None,
    authorization=None,
):
    from memory.v2.schema_v3 import (
        LINK_ENTITY_TYPES,
        LINK_RELATION_TYPES,
        utc_now_iso,
        validate_confidence,
    )

    if source_type not in LINK_ENTITY_TYPES or target_type not in LINK_ENTITY_TYPES:
        raise ValueError("Invalid link entity type.")
    if relation_type not in LINK_RELATION_TYPES:
        raise ValueError(f"Invalid relation_type: {relation_type!r}")
    conf = validate_confidence(confidence)
    sid, tid = str(source_id), str(target_id)
    request = {
        "source_type": source_type,
        "source_id": sid,
        "target_type": target_type,
        "target_id": tid,
        "relation_type": relation_type,
        "provenance": dict(provenance or {}),
        "confidence": conf,
    }
    _require_write_authorization(
        authorization, "create_memory_link", request, resource_id=None
    )

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "memory_links")
        replay, prior_id = _prior_receipt(connection, authorization, "create_memory_link")
        if replay:
            connection.commit()
            return prior_id
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        cursor = connection.cursor()
        _validate_entity_exists(cursor, tables, source_type, sid)
        _validate_entity_exists(cursor, tables, target_type, tid)
        prov_enc = encrypt_value(
            json.dumps(dict(provenance or {}), ensure_ascii=False, sort_keys=True)
        )
        cursor.execute(
            """
            INSERT OR IGNORE INTO memory_links
                (source_type, source_id, target_type, target_id, relation_type,
                 provenance, confidence, created_at, status, request_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
            """,
            (source_type, sid, target_type, tid, relation_type,
             prov_enc, conf, utc_now_iso(), authorization.request_id),
        )
        if cursor.lastrowid:
            link_id = cursor.lastrowid
        else:
            row = cursor.execute(
                "SELECT link_id FROM memory_links WHERE source_type = ? AND source_id = ? "
                "AND target_type = ? AND target_id = ? AND relation_type = ?",
                (source_type, sid, target_type, tid, relation_type),
            ).fetchone()
            link_id = row[0] if row else 0
        _record_receipt(connection, authorization, "create_memory_link", link_id)
        _commit_authorized_write(connection, authorization, "create_memory_link", link_id)
        return link_id
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_memory_links(
    *,
    source_type=None,
    source_id=None,
    target_type=None,
    target_id=None,
    relation_type=None,
    status="active",
    sensitive_access_authorization=None,
    expected_request_id=None,
    expected_policy_version=None,
):
    allow_sensitive = _resolve_sensitive_read_permission(
        sensitive_access_authorization,
        scope="sensitive_memory_read_all",
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )
    connection = connect_db()
    try:
        if not _table_exists(connection, "memory_links"):
            return []
        clauses, params = [], []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if source_type is not None:
            clauses.append("source_type = ?")
            params.append(source_type)
        if source_id is not None:
            clauses.append("source_id = ?")
            params.append(str(source_id))
        if target_type is not None:
            clauses.append("target_type = ?")
            params.append(target_type)
        if target_id is not None:
            clauses.append("target_id = ?")
            params.append(str(target_id))
        if relation_type is not None:
            clauses.append("relation_type = ?")
            params.append(relation_type)
        if not allow_sensitive:
            mem_cols = _table_columns(connection, "memories")
            if "sensitivity" in mem_cols:
                clauses.append(
                    "NOT (source_type = 'memory' AND NOT EXISTS ("
                    "SELECT 1 FROM memories m WHERE CAST(m.id AS TEXT) = memory_links.source_id "
                    "AND LOWER(COALESCE(m.sensitivity, '')) IN ('normal', 'low')))"
                )
                clauses.append(
                    "NOT (target_type = 'memory' AND NOT EXISTS ("
                    "SELECT 1 FROM memories m WHERE CAST(m.id AS TEXT) = memory_links.target_id "
                    "AND LOWER(COALESCE(m.sensitivity, '')) IN ('normal', 'low')))"
                )
            if _table_exists(connection, "episodes"):
                clauses.append(
                    "NOT (source_type = 'episode' AND NOT EXISTS ("
                    "SELECT 1 FROM episodes e WHERE e.episode_id = memory_links.source_id "
                    "AND LOWER(COALESCE(e.sensitivity, '')) IN ('normal', 'low')))"
                )
                clauses.append(
                    "NOT (target_type = 'episode' AND NOT EXISTS ("
                    "SELECT 1 FROM episodes e WHERE e.episode_id = memory_links.target_id "
                    "AND LOWER(COALESCE(e.sensitivity, '')) IN ('normal', 'low')))"
                )
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = connection.execute(
            f"SELECT link_id, source_type, source_id, target_type, target_id, "
            f"relation_type, provenance, confidence, created_at, status, request_id "
            f"FROM memory_links {where} ORDER BY link_id",
            tuple(params),
        ).fetchall()
    finally:
        connection.close()

    links = []
    for row in rows:
        raw_prov = decrypt_value(row[6])
        try:
            prov = json.loads(raw_prov) if raw_prov else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            prov = {}
        links.append({
            "link_id": row[0],
            "source_type": row[1],
            "source_id": row[2],
            "target_type": row[3],
            "target_id": row[4],
            "relation_type": row[5],
            "provenance": prov if isinstance(prov, dict) else {},
            "confidence": row[7],
            "created_at": row[8],
            "status": row[9],
            "request_id": row[10],
        })
    return links


def archive_memory_link(link_id, *, authorization=None):
    lid = int(link_id)
    _require_write_authorization(
        authorization, "archive_memory_link", {"link_id": lid}, resource_id=lid
    )
    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "memory_links")
        replay, prior = _prior_receipt(connection, authorization, "archive_memory_link")
        if replay:
            connection.commit()
            return bool(prior)
        changed = connection.execute(
            "UPDATE memory_links SET status = 'archived', request_id = ? WHERE link_id = ?",
            (authorization.request_id, lid),
        ).rowcount
        _record_receipt(connection, authorization, "archive_memory_link", changed)
        _commit_authorized_write(connection, authorization, "archive_memory_link", lid)
        return changed > 0
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def apply_consolidation_atomic(proposal, *, authorization=None):
    """Apply status transition, history snapshot, link, and receipt in ONE transaction.

    Rolls back every change on stale version, missing record, duplicate conflict,
    or any link/history/audit failure so partial consolidation states cannot exist.
    """
    from memory.v2.schema_v3 import LINK_RELATION_TYPES, utc_now_iso

    primary_id = int(proposal.primary_id)
    secondary_id = int(proposal.secondary_id)
    if primary_id == secondary_id:
        raise ValueError("Cannot consolidate a memory record with itself.")
    relation_type = proposal.relation_type()
    if relation_type not in LINK_RELATION_TYPES:
        raise ValueError(f"Invalid consolidation relation_type: {relation_type!r}")
    target_status = proposal.target_status()
    request = proposal.to_request_dict()
    _require_write_authorization(
        authorization, "consolidate_memories", request, resource_id=None
    )

    connection = _connect_db()
    try:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_v3_table(connection, "memory_links")
        replay, prior_link_id = _prior_receipt(connection, authorization, "consolidate_memories")
        if replay:
            connection.commit()
            return {
                "kind": proposal.kind,
                "status_updated": bool(target_status),
                "link_id": prior_link_id,
                "replayed": True,
            }

        cursor = connection.cursor()
        cols = _table_columns(connection, "memories")
        has_updated_at = "updated_at" in cols

        # 1. Verify both records exist and check optimistic timestamps / status.
        primary_snap = _fetch_memory_snapshot(cursor, primary_id)
        secondary_snap = _fetch_memory_snapshot(cursor, secondary_id)
        if primary_snap is None or secondary_snap is None:
            raise LookupError("One or both memories targeted for consolidation no longer exist.")

        if has_updated_at:
            p_ver = cursor.execute(
                "SELECT COALESCE(updated_at, created_at) FROM memories WHERE id = ?",
                (primary_id,),
            ).fetchone()[0]
            s_ver = cursor.execute(
                "SELECT COALESCE(updated_at, created_at) FROM memories WHERE id = ?",
                (secondary_id,),
            ).fetchone()[0]
        else:
            p_ver = cursor.execute("SELECT created_at FROM memories WHERE id = ?", (primary_id,)).fetchone()[0]
            s_ver = cursor.execute("SELECT created_at FROM memories WHERE id = ?", (secondary_id,)).fetchone()[0]

        if proposal.expected_primary_updated_at and p_ver != proposal.expected_primary_updated_at:
            raise RuntimeError("Stale consolidation proposal: primary memory was modified.")
        if proposal.expected_secondary_updated_at and s_ver != proposal.expected_secondary_updated_at:
            raise RuntimeError("Stale consolidation proposal: secondary memory was modified.")

        current_sec_status = decrypt_value(secondary_snap["status"])
        if proposal.expected_secondary_status is not None and current_sec_status != proposal.expected_secondary_status:
            raise RuntimeError(
                f"Stale consolidation proposal: secondary status changed from "
                f"{proposal.expected_secondary_status!r} to {current_sec_status!r}."
            )

        # 2. Apply status transition + history inside the same transaction.
        status_updated = False
        now_iso = utc_now_iso()
        if target_status is not None:
            if current_sec_status in ("soft_deleted", "archived", "past", "superseded"):
                raise RuntimeError(
                    f"Secondary memory is already in non-active status '{current_sec_status}'."
                )
            new_values = dict(secondary_snap, status=encrypt_value(target_status))
            _append_memory_history(cursor, secondary_id, secondary_snap, new_values, authorization.request_id)
            if has_updated_at:
                cursor.execute(
                    "UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                    (new_values["status"], now_iso, secondary_id),
                )
            else:
                cursor.execute(
                    "UPDATE memories SET status = ? WHERE id = ?",
                    (new_values["status"], secondary_id),
                )
            status_updated = True

        # 3. Create typed relationship link inside the same transaction.
        prov_payload = {
            "consolidation_kind": proposal.kind,
            "reason": proposal.reason,
            "similarity": proposal.similarity,
            "request_id": authorization.request_id,
        }
        prov_enc = encrypt_value(json.dumps(prov_payload, ensure_ascii=False, sort_keys=True))
        confidence = min(0.95, max(0.5, float(proposal.similarity or 0.6)))
        cursor.execute(
            """
            INSERT OR IGNORE INTO memory_links
                (source_type, source_id, target_type, target_id, relation_type,
                 provenance, confidence, created_at, status, request_id)
            VALUES ('memory', ?, 'memory', ?, ?, ?, ?, ?, 'active', ?)
            """,
            (str(primary_id), str(secondary_id), relation_type,
             prov_enc, confidence, now_iso, authorization.request_id),
        )
        if cursor.lastrowid:
            link_id = cursor.lastrowid
        else:
            row = cursor.execute(
                "SELECT link_id FROM memory_links WHERE source_type = 'memory' "
                "AND source_id = ? AND target_type = 'memory' AND target_id = ? "
                "AND relation_type = ?",
                (str(primary_id), str(secondary_id), relation_type),
            ).fetchone()
            link_id = row[0] if row else None
        if link_id is None:
            raise RuntimeError("Consolidation failed to record the required relationship link.")

        # 4. Record idempotency receipt and commit ONCE.
        _record_receipt(connection, authorization, "consolidate_memories", link_id)
        _commit_authorized_write(connection, authorization, "consolidate_memories", link_id)
        return {
            "kind": proposal.kind,
            "status_updated": status_updated,
            "link_id": link_id,
            "replayed": False,
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
