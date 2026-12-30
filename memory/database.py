
import sqlite3
import json
import keyring
import os
import stat
import threading

from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken
from memory.authorization import consume_memory_write_grant
from security.audit import record_security_event


# ==========================================
# CONFIGURATION
# ==========================================

DATABASE_PATH = Path(__file__).resolve().parent / "memory.db"

KEYCHAIN_SERVICE = "SHWAN"
KEYCHAIN_ACCOUNT = "memory-encryption-key"

MAX_ENCRYPTION_LAYERS = 20

_cipher = None
_cipher_lock = threading.RLock()

# Sentinel distinguishing an omitted optional update field from an explicit None.
UNSET = object()


# ==========================================
# ENCRYPTION ENGINE
# ==========================================

def get_cipher():

    global _cipher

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

        _cipher = Fernet(key.encode("utf-8"))
        return _cipher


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

class _DescriptorReadOnlyConnection(sqlite3.Connection):
    """sqlite3.Connection bound to an already-verified read-only file descriptor.

    SQLite opens ``file:/dev/fd/<fd>?mode=ro`` so replacing the filesystem path
    after verification cannot redirect reads to a different inode. The verified
    descriptor stays open for the connection lifetime and is released on close
    (with a finalizer fallback to avoid descriptor leaks).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._verified_fd = None
        self._fd_lock = threading.Lock()

    def _attach_verified_fd(self, fd: int) -> None:
        self._verified_fd = fd

    def _release_verified_fd(self) -> None:
        with self._fd_lock:
            fd = self._verified_fd
            self._verified_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._release_verified_fd()

    def __del__(self):
        self._release_verified_fd()


def _verify_safe_db_path(db_path: Path, *, allow_create: bool = False) -> Path:
    parent = db_path.parent
    if parent.is_symlink():
        raise RuntimeError("Memory database parent directory must not be a symlink.")
    if db_path.is_symlink():
        raise RuntimeError("Memory database path must not be a symlink.")
    if not allow_create and not db_path.exists():
        raise FileNotFoundError(db_path)
    return db_path


def connect_db_readonly(db_path: str | Path) -> _DescriptorReadOnlyConnection:
    """Open ``db_path`` read-only via a verified file descriptor (/dev/fd)."""
    path = _verify_safe_db_path(Path(db_path), allow_create=False)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise RuntimeError("Memory database path is not a regular file.")
        connection = sqlite3.connect(
            f"file:/dev/fd/{descriptor}?mode=ro",
            uri=True,
            factory=_DescriptorReadOnlyConnection,
        )
    except Exception:
        os.close(descriptor)
        raise
    connection._attach_verified_fd(descriptor)
    return connection


def connect_db():
    """Return a descriptor-backed read-only connection for consumers."""
    return connect_db_readonly(DATABASE_PATH)


def _connect_db():
    """Internal writable connection; write APIs validate grants before using it.

    Note: macOS /dev/fd does not support writable SQLite journal/sidecar files,
    so writable opens enforce non-symlink parent/target, O_NOFOLLOW, regular-file
    checks, 0o600 permissions, and immediate post-open inode verification.
    """
    db_path = _verify_safe_db_path(Path(DATABASE_PATH), allow_create=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(db_path, flags, 0o600)
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise RuntimeError("Memory database path is not a regular file.")
        os.fchmod(descriptor, 0o600)
        expected_inode = (file_stat.st_dev, file_stat.st_ino)
    finally:
        os.close(descriptor)
    connection = sqlite3.connect(db_path)
    try:
        after_stat = os.lstat(db_path)
        if (
            stat.S_ISLNK(after_stat.st_mode)
            or not stat.S_ISREG(after_stat.st_mode)
            or (after_stat.st_dev, after_stat.st_ino) != expected_inode
        ):
            raise RuntimeError("Memory database path was replaced during open.")
    except Exception:
        connection.close()
        raise
    return connection


def _require_write_authorization(authorization, operation, request):
    resource_id = request.get("memory_id")
    if not consume_memory_write_grant(authorization, operation, request,
                                     resource_id=resource_id):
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
    authorization=None
):

    request = dict(category=category, content=content, embedding=embedding,
                   memory_type=memory_type, subject=subject, status=status,
                   attribute=attribute, value=value, source=source)
    _require_write_authorization(authorization, "save_memory", request)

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

        cursor.execute("""
            INSERT INTO memories (
                category,
                content,
                embedding,
                memory_type,
                subject,
                status,
                attribute,
                value,
                source,
                request_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            encrypted_category,
            encrypted_content,
            encrypted_embedding,
            encrypted_type,
            encrypted_subject,
            encrypted_status,
            encrypt_value(attribute),
            encrypt_value(value),
            encrypt_value(source),
            authorization.request_id
        ))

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

def get_memories():

    connection = connect_db()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                id,
                category,
                content,
                created_at,
                embedding
            FROM memories
            ORDER BY id
        """)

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


def get_structured_memories():

    connection = connect_db()

    try:

        cursor = connection.cursor()

        cursor.execute("""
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
            ORDER BY id
        """)

        records = cursor.fetchall()

    finally:

        connection.close()

    memories = []

    for record in records:

        (
            memory_id,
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
        ) = record

        memories.append({

            "id": memory_id,
            "category": decrypt_value(category),
            "content": decrypt_value(content),
            "created_at": created_at,
            "embedding": decrypt_value(embedding),
            "memory_type": decrypt_value(memory_type),
            "subject": decrypt_value(subject),
            "status": decrypt_value(status),
            "attribute": decrypt_value(attribute),
            "value": decrypt_value(value),
            "source": decrypt_value(source)

        })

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
        for memory_id, old_values, new_values in snapshots:
            _append_memory_history(cursor, memory_id, old_values, new_values,
                                   authorization.request_id)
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

def get_memory_history(memory_id):

    connection = connect_db()

    try:

        cursor = connection.cursor()

        cursor.execute("""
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
                request_id
            FROM memory_history
            WHERE memory_id = ?
            ORDER BY id DESC
        """, (memory_id,))

        records = cursor.fetchall()

    finally:

        connection.close()

    history = []

    for record in records:

        history.append({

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

        })

    return history


# ==========================================
# MEMORY DELETION
# ==========================================

def purge_memory(memory_id, *, authorization=None):
    """Permanently remove a memory, its history and any archived copy."""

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
        total = 0
        for memory_id in memory_ids:
            total += connection.execute("DELETE FROM memories WHERE id = ?",
                                        (memory_id,)).rowcount
            connection.execute("DELETE FROM memory_history WHERE memory_id = ?",
                               (memory_id,))
            if "memory_archive" in tables:
                connection.execute("DELETE FROM memory_archive WHERE original_memory_id = ?",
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
