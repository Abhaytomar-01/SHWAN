
import sqlite3
import json
import keyring

from pathlib import Path
from urllib.parse import quote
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


# ==========================================
# ENCRYPTION ENGINE
# ==========================================

def get_cipher():

    global _cipher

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

def connect_db():
    """Return a read-only connection for consumers outside the memory store."""
    path = quote(str(Path(DATABASE_PATH).resolve()))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _connect_db():
    """Internal writable connection; write APIs validate grants before using it."""
    return sqlite3.connect(DATABASE_PATH)


def _require_write_authorization(authorization, operation, request):
    if not consume_memory_write_grant(authorization, operation, request):
        record_security_event("authorization_denied", operation=operation,
                              decision="denied", reason_code="missing_or_invalid_grant",
                              source="memory_database")
        raise PermissionError("A valid one-use memory authorization is required.")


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

def create_tables(connection):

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
            "source": "TEXT"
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
            "new_status": "TEXT"
        }
    )

    connection.commit()

    print("Memory database initialized.")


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
                source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            encrypted_category,
            encrypted_content,
            encrypted_embedding,
            encrypted_type,
            encrypted_subject,
            encrypted_status,
            encrypt_value(attribute),
            encrypt_value(value),
            encrypt_value(source)
        ))

        connection.commit()

        return cursor.lastrowid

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

        cursor = connection.cursor()

        cursor.execute("""
            UPDATE memories
            SET memory_type = ?,
                subject = ?,
                status = ?
            WHERE id = ?
        """, (
            encrypt_value(memory_type),
            encrypt_value(subject),
            encrypt_value(status),
            memory_id
        ))

        updated = cursor.rowcount > 0

        connection.commit()

        return updated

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

        connection.commit()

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
    authorization=None
):

    _require_write_authorization(
        authorization, "update_memory_with_history",
        dict(memory_id=memory_id, new_category=new_category,
             new_content=new_content, new_embedding=new_embedding,
             memory_type=memory_type, subject=subject, status=status),
    )

    connection = _connect_db()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                category,
                content,
                embedding,
                memory_type,
                subject,
                status
            FROM memories
            WHERE id = ?
        """, (memory_id,))

        record = cursor.fetchone()

        if record is None:
            return False

        old_category = decrypt_value(record[0])
        old_content = decrypt_value(record[1])
        old_embedding = decrypt_value(record[2])

        old_type = decrypt_value(record[3])
        old_subject = decrypt_value(record[4])
        old_status = decrypt_value(record[5])

        encrypted_new_category = encrypt_value(new_category)
        encrypted_new_content = encrypt_value(new_content)

        new_embedding_data = json.dumps(new_embedding)

        encrypted_new_embedding = encrypt_value(
            new_embedding_data
        )

        encrypted_new_type = encrypt_value(memory_type)
        encrypted_new_subject = encrypt_value(subject)
        encrypted_new_status = encrypt_value(status)

        cursor.execute("""
            INSERT INTO memory_history (
                memory_id,
                old_category,
                old_content,
                old_embedding,
                new_category,
                new_content,
                new_embedding,
                old_memory_type,
                old_subject,
                old_status,
                new_memory_type,
                new_subject,
                new_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            memory_id,
            encrypt_value(old_category),
            encrypt_value(old_content),
            encrypt_value(old_embedding),
            encrypted_new_category,
            encrypted_new_content,
            encrypted_new_embedding,
            encrypt_value(old_type),
            encrypt_value(old_subject),
            encrypt_value(old_status),
            encrypted_new_type,
            encrypted_new_subject,
            encrypted_new_status
        ))

        cursor.execute("""
            UPDATE memories
            SET category = ?,
                content = ?,
                embedding = ?,
                memory_type = ?,
                subject = ?,
                status = ?,
                attribute = NULL,
                value = NULL
            WHERE id = ?
        """, (
            encrypted_new_category,
            encrypted_new_content,
            encrypted_new_embedding,
            encrypted_new_type,
            encrypted_new_subject,
            encrypted_new_status,
            memory_id
        ))

        connection.commit()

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
                new_status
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
            "new_status": decrypt_value(record[12])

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

        with connection:
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            deleted = connection.execute(
                "DELETE FROM memories WHERE id = ?", (memory_id,)
            ).rowcount
            connection.execute(
                "DELETE FROM memory_history WHERE memory_id = ?", (memory_id,)
            )
            if "memory_archive" in tables:
                deleted += connection.execute(
                    "DELETE FROM memory_archive WHERE original_memory_id = ?",
                    (memory_id,)
                ).rowcount

        return deleted > 0

    finally:
        connection.close()


def delete_memory(memory_id, *, authorization=None):

    _require_write_authorization(
        authorization, "delete_memory", {"memory_id": memory_id},
    )

    connection = _connect_db()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            DELETE FROM memories
            WHERE id = ?
        """, (memory_id,))

        deleted = cursor.rowcount > 0

        connection.commit()

        return deleted

    finally:

        connection.close()
