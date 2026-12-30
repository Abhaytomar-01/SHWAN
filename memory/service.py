"""Trusted memory-service boundary for reads and authorized writes."""

from memory import database
from memory.database import UNSET
from memory.authorization import (
    MemoryWriteGrant,
    request_memory_write_approval, request_memory_maintenance_grant,
)
from security.audit import record_security_event


def initialize_memory_store():
    grant = request_memory_maintenance_grant(
        "initialize_memory_schema", {"schema_version": 2},
        reason="schema_initialization",
    )
    connection = database._connect_db()
    try:
        database.create_tables(connection, authorization=grant)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_memories():
    return database.get_memories()


def get_structured_memories():
    return database.get_structured_memories()


def get_memories_without_embeddings():
    return database.get_memories_without_embeddings()


def get_memory_history(memory_id):
    return database.get_memory_history(memory_id)


def authorize_user_write(operation, request, prompt, *, resource_id=None,
                         spoken_prompt=None, request_id=None, strong=False,
                         source="typed"):
    return request_memory_write_approval(
        operation, request, prompt, resource_id=resource_id,
        spoken_prompt=spoken_prompt, request_id=request_id, strong=strong, source=source,
    )


def _require_grant(authorization, operation):
    if not isinstance(authorization, MemoryWriteGrant):
        raise PermissionError(f"Authorization is required for {operation}.")


def _failed(authorization, operation):
    record_security_event(
        "memory_write_failed", operation=operation,
        request_id=getattr(authorization, "request_id", None),
        grant_id=getattr(authorization, "grant_id", None), decision="failed",
        reason_code="storage_exception",
        source=getattr(authorization, "source", None),
    )


def save_memory(category, content, embedding=None, memory_type=None, subject=None,
                status=None, attribute=None, value=None, source=None, *,
                authorization):
    _require_grant(authorization, "save_memory")
    try:
        return database.save_memory(
            category, content, embedding, memory_type, subject, status,
            attribute, value, source, authorization=authorization,
        )
    except Exception:
        _failed(authorization, "save_memory")
        raise


def save_memory_with_replacements(category, content, embedding=None, memory_type=None,
                                  subject=None, status=None, attribute=None, value=None,
                                  source=None, replace_ids=(), *, authorization):
    _require_grant(authorization, "save_memory_with_replacements")
    try:
        return database.save_memory_with_replacements(
            category, content, embedding, memory_type, subject, status,
            attribute, value, source, replace_ids, authorization=authorization,
        )
    except Exception:
        _failed(authorization, "save_memory_with_replacements")
        raise


def update_memory_statuses(updates, *, authorization):
    _require_grant(authorization, "update_memory_statuses")
    try:
        return database.update_memory_statuses(updates, authorization=authorization)
    except Exception:
        _failed(authorization, "update_memory_statuses")
        raise


def update_memory_metadata(memory_id, memory_type, subject, status, *, authorization):
    _require_grant(authorization, "update_memory_metadata")
    try:
        return database.update_memory_metadata(memory_id, memory_type, subject,
                                               status, authorization=authorization)
    except Exception:
        _failed(authorization, "update_memory_metadata")
        raise


def update_memory_embedding(memory_id, embedding, *, authorization):
    _require_grant(authorization, "update_memory_embedding")
    try:
        return database.update_memory_embedding(memory_id, embedding,
                                                authorization=authorization)
    except Exception:
        _failed(authorization, "update_memory_embedding")
        raise


def update_memory_with_history(memory_id, new_category, new_content, new_embedding,
                               memory_type=None, subject=None, status=None, *,
                               attribute=UNSET, value=UNSET, source=UNSET,
                               authorization):
    _require_grant(authorization, "update_memory_with_history")
    try:
        return database.update_memory_with_history(
            memory_id, new_category, new_content, new_embedding, memory_type,
            subject, status, attribute=attribute, value=value, source=source,
            authorization=authorization,
        )
    except Exception:
        _failed(authorization, "update_memory_with_history")
        raise


def delete_memory(memory_id, *, authorization):
    _require_grant(authorization, "delete_memory")
    try:
        return database.delete_memory(memory_id, authorization=authorization)
    except Exception:
        _failed(authorization, "delete_memory")
        raise


def purge_memory(memory_id, *, authorization):
    _require_grant(authorization, "purge_memory")
    try:
        return database.purge_memory(memory_id, authorization=authorization)
    except Exception:
        _failed(authorization, "purge_memory")
        raise


def purge_memories(memory_ids, *, authorization):
    _require_grant(authorization, "purge_memories")
    try:
        return database.purge_memories(memory_ids, authorization=authorization)
    except Exception:
        _failed(authorization, "purge_memories")
        raise


def update_memory_metadata_for_maintenance(memory_id, memory_type, subject, status, *, reason):
    request = dict(memory_id=memory_id, memory_type=memory_type,
                   subject=subject, status=status)
    grant = request_memory_maintenance_grant(
        "update_memory_metadata", request, resource_id=memory_id, reason=reason,
    )
    return update_memory_metadata(memory_id, memory_type, subject, status,
                                  authorization=grant)


def update_memory_embedding_for_maintenance(memory_id, embedding, *, reason):
    request = dict(memory_id=memory_id, embedding=embedding)
    grant = request_memory_maintenance_grant(
        "update_memory_embedding", request, resource_id=memory_id, reason=reason,
    )
    return update_memory_embedding(memory_id, embedding, authorization=grant)

