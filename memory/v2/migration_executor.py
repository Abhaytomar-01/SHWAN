"""Transactional and reversible Memory Engine v2 migration."""

import sqlite3
from datetime import datetime, timezone

from memory import database
from memory.authorization import request_memory_write_approval, consume_memory_write_grant
from security.audit import record_security_event


EXPECTED_IDS = set(range(1, 20))

EXPECTED_CONTENT = {
    2: "My favourite programming language is C++.",
    3: "My favourite game is GTA V.",
    4: "My favourite game is GTA V.",
    5: "My favourite programming language is C++.",
    6: "I use a MacBook Air M5.What's my favourite game?",
    8: "SHWAN encryption is working",
    9: "SHWAN encryption is working",
    10: "SHWAN encryption is working",
    11: "SHWAN encryption is working",
    12: "I am learning C++ and building a local AI assistant called SHWAN.",
    13: "I enjoy playing GTA V",
    14: "I like playing GTA V",
    15: "I enjoy playing GTA V",
    16: "I am learning C++",
    19: "My favourite programming language is Python",
}

ARCHIVE_REASONS = {
    4: ("Duplicate of memory 3", 3),
    5: ("Duplicate of memory 2", 2),
    8: ("Temporary encryption test record", None),
    9: ("Temporary encryption test record", None),
    10: ("Temporary encryption test record", None),
    11: ("Temporary encryption test record", None),
    14: ("Equivalent GTA V preference", 13),
    15: ("Duplicate of memory 13", 13),
    19: ("Incorrect favourite-language claim", None),
}

ARCHIVE_COLUMNS = (
    "original_memory_id",
    "category",
    "content",
    "created_at",
    "embedding",
    "memory_type",
    "subject",
    "status",
    "archived_at",
    "archive_reason",
    "replacement_id",
)


def create_archive_table(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS memory_archive (
            original_memory_id INTEGER PRIMARY KEY,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP,
            embedding TEXT,
            memory_type TEXT,
            subject TEXT,
            status TEXT,
            archived_at TEXT NOT NULL,
            archive_reason TEXT NOT NULL,
            replacement_id INTEGER
        )
    """)


def _read_record(connection, memory_id):
    row = connection.execute("""
        SELECT id, category, content, created_at,
               embedding, memory_type, subject, status
        FROM memories
        WHERE id = ?
    """, (memory_id,)).fetchone()

    return row


def _validate_database(connection, decrypt):
    rows = connection.execute("""
        SELECT id, category, content, created_at,
               embedding, memory_type, subject, status
        FROM memories
        ORDER BY id
    """).fetchall()

    actual_ids = {row[0] for row in rows}

    if actual_ids != EXPECTED_IDS:
        raise RuntimeError(
            f"Unexpected database IDs. Expected {sorted(EXPECTED_IDS)}, "
            f"found {sorted(actual_ids)}. Migration aborted."
        )

    by_id = {row[0]: row for row in rows}

    for memory_id, expected_content in EXPECTED_CONTENT.items():
        actual_content = decrypt(by_id[memory_id][2])

        if actual_content != expected_content:
            raise RuntimeError(
                f"Memory {memory_id} does not match the approved manifest. "
                "Migration aborted."
            )

    # Validate metadata of records used as authoritative references.
    expected_metadata = {
        2: ("personal", "preference", "C++", "current"),
        3: ("personal", "preference", "GTA V", "current"),
        13: ("general", "preference", "playing GTA V", "current"),
        16: ("general", "learning", "C++", "active"),
    }

    for memory_id, expected in expected_metadata.items():
        row = by_id[memory_id]
        actual = (
            decrypt(row[1]),
            decrypt(row[5]),
            decrypt(row[6]),
            decrypt(row[7]),
        )

        if actual != expected:
            raise RuntimeError(
                f"Reference metadata mismatch for memory {memory_id}."
            )

    return by_id


def _write_history(
    connection,
    memory_id,
    old_row,
    new_category,
    new_content,
    new_type,
    new_subject,
    new_status,
    encrypt,
):
    new_values = (
        encrypt(new_category),
        encrypt(new_content),
        None,  # Invalidate stale embedding.
        encrypt(new_type),
        encrypt(new_subject),
        encrypt(new_status),
    )

    connection.execute("""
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
        old_row[1],
        old_row[2],
        old_row[4],
        new_values[0],
        new_values[1],
        new_values[2],
        old_row[5],
        old_row[6],
        old_row[7],
        new_values[3],
        new_values[4],
        new_values[5],
    ))

    connection.execute("""
        UPDATE memories
        SET category = ?,
            content = ?,
            embedding = NULL,
            memory_type = ?,
            subject = ?,
            status = ?
        WHERE id = ?
    """, (
        new_values[0],
        new_values[1],
        new_values[3],
        new_values[4],
        new_values[5],
        memory_id,
    ))


def apply_migration(connection, encrypt, decrypt, *, authorization=None):
    """Apply the approved migration atomically."""

    if not consume_memory_write_grant(
        authorization, "apply_memory_migration", {"migration": "v2_cleanup"}
    ):
        record_security_event("authorization_denied", operation="apply_memory_migration",
                              decision="denied", reason_code="missing_or_invalid_grant",
                              source="migration_executor")
        raise PermissionError("A one-use authorization is required for migration.")

    try:
        record_security_event("maintenance_started", operation="apply_memory_migration",
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="started",
                              source=authorization.source)
        connection.execute("BEGIN IMMEDIATE")

        create_archive_table(connection)
        records = _validate_database(connection, decrypt)

        # 1. Reversible archival: copy encrypted values verbatim.
        for memory_id, (reason, replacement_id) in ARCHIVE_REASONS.items():
            row = records[memory_id]

            connection.execute("""
                INSERT INTO memory_archive (
                    original_memory_id,
                    category,
                    content,
                    created_at,
                    embedding,
                    memory_type,
                    subject,
                    status,
                    archived_at,
                    archive_reason,
                    replacement_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                row[0], row[1], row[2], row[3],
                row[4], row[5], row[6], row[7],
                datetime.now(timezone.utc).isoformat(),
                reason,
                replacement_id,
            ))

            connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,),
            )

        # 2. Repair malformed MacBook fact.
        row = _read_record(connection, 6)

        _write_history(
            connection, 6, row,
            "personal",
            "I use a MacBook Air M5.",
            "possession",
            "MacBook Air M5",
            "current",
            encrypt,
        )

        # 3. Convert combined fact into SHWAN project fact.
        # Existing ID 16 already contains the C++ learning fact.
        row = _read_record(connection, 12)

        _write_history(
            connection, 12, row,
            "project",
            "I am building a local AI assistant called SHWAN.",
            "project",
            "SHWAN",
            "active",
            encrypt,
        )

        connection.commit()

        record_security_event("maintenance_completed", operation="apply_memory_migration",
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="success",
                              source=authorization.source)

        return {
            "status": "success",
            "archived": len(ARCHIVE_REASONS),
            "repaired": 1,
            "reclassified": 1,
            "permanent_deletions": 0,
        }

    except Exception:
        connection.rollback()
        record_security_event("maintenance_failed", operation="apply_memory_migration",
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="failed",
                              reason_code="migration_exception", source=authorization.source)
        raise


def execute_live_migration():
    """Execute against SHWAN's real database after typed strong approval."""

    request = {"migration": "v2_cleanup"}
    grant = request_memory_write_approval(
        "apply_memory_migration", request,
        "Apply the reversible Memory Engine v2 cleanup: archive selected duplicate records and repair two structured records?",
        strong=True, source="explicit_migration_approval",
    )
    if grant is None:
        return {"status": "not_approved"}

    connection = database._connect_db()

    try:
        result = apply_migration(
            connection,
            database.encrypt_value,
            database.decrypt_value,
            authorization=grant,
        )
        return result
    finally:
        connection.close()


def restore_archived_memory(connection, memory_id, *, authorization=None):
    if not consume_memory_write_grant(
        authorization, "restore_archived_memory", {"memory_id": memory_id},
        resource_id=memory_id,
    ):
        record_security_event("authorization_denied", operation="restore_archived_memory",
                              subject_id=memory_id, decision="denied",
                              reason_code="missing_or_invalid_grant",
                              source="migration_executor")
        raise PermissionError("A one-use authorization is required to restore an archive.")
    table_exists = connection.execute("""
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = 'memory_archive'
    """).fetchone()

    if not table_exists:
        raise ValueError("Archive table does not exist.")

    record_security_event("maintenance_started", operation="restore_archived_memory",
                          subject_id=memory_id, request_id=authorization.request_id,
                          grant_id=authorization.grant_id, decision="started",
                          source=authorization.source)
    connection.execute("BEGIN IMMEDIATE")

    try:
        row = connection.execute("""
            SELECT category, content, created_at, embedding,
                   memory_type, subject, status
            FROM memory_archive
            WHERE original_memory_id = ?
        """, (memory_id,)).fetchone()

        if row is None:
            raise ValueError(f"No archived memory found for ID {memory_id}.")

        existing = connection.execute(
            "SELECT 1 FROM memories WHERE id = ?",
            (memory_id,)
        ).fetchone()

        if existing:
            raise RuntimeError(
                f"Memory ID {memory_id} already exists in active memories."
            )

        connection.execute("""
            INSERT INTO memories (
                id, category, content, created_at, embedding,
                memory_type, subject, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (memory_id, *row))

        connection.execute("""
            DELETE FROM memory_archive
            WHERE original_memory_id = ?
        """, (memory_id,))

        connection.commit()
        record_security_event("memory_write", operation="restore_archived_memory",
                              subject_id=memory_id, request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="success",
                              result="committed", source=authorization.source)

    except Exception:
        connection.rollback()
        record_security_event("maintenance_failed", operation="restore_archived_memory",
                              subject_id=memory_id, request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="failed",
                              reason_code="restore_exception", source=authorization.source)
        raise

    return True
