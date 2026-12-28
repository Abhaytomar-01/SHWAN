"""Authorized memory write facade used by application request paths."""

from memory import database
from memory.authorization import authorize_memory_write
from security.audit import record_security_event


def _grant(operation, request, approved, source):
    return authorize_memory_write(operation, request, approved=approved, source=source)


def save_memory(category, content, embedding=None, memory_type=None, subject=None,
                status=None, attribute=None, value=None, source=None, *,
                approved=False, authorization_source="user"):
    request = dict(category=category, content=content, embedding=embedding,
                   memory_type=memory_type, subject=subject, status=status,
                   attribute=attribute, value=value, source=source)
    grant = _grant("save_memory", request, approved, authorization_source)
    if grant is None:
        return None
    result = database.save_memory(**request, authorization=grant)
    record_security_event("memory_write", operation="save_memory",
                          subject_id=result, decision="success", source=authorization_source)
    return result


def update_memory_metadata(memory_id, memory_type, subject, status, *,
                           approved=False, authorization_source="user"):
    request = dict(memory_id=memory_id, memory_type=memory_type,
                   subject=subject, status=status)
    grant = _grant("update_memory_metadata", request, approved, authorization_source)
    if grant is None:
        return False
    result = database.update_memory_metadata(**request, authorization=grant)
    if result:
        record_security_event("memory_write", operation="update_metadata",
                              subject_id=memory_id, decision="success", source=authorization_source)
    return result


def update_memory_embedding(memory_id, embedding, *, approved=False,
                            authorization_source="maintenance"):
    request = dict(memory_id=memory_id, embedding=embedding)
    grant = _grant("update_memory_embedding", request, approved, authorization_source)
    if grant is None:
        return False
    database.update_memory_embedding(memory_id, embedding, authorization=grant)
    record_security_event("memory_write", operation="update_embedding",
                          subject_id=memory_id, decision="success", source=authorization_source)
    return True


def update_memory_with_history(memory_id, new_category, new_content, new_embedding,
                               memory_type=None, subject=None, status=None, *,
                               approved=False, authorization_source="user"):
    request = dict(memory_id=memory_id, new_category=new_category,
                   new_content=new_content, new_embedding=new_embedding,
                   memory_type=memory_type, subject=subject, status=status)
    grant = _grant("update_memory_with_history", request, approved, authorization_source)
    if grant is None:
        return False
    result = database.update_memory_with_history(**request, authorization=grant)
    if result:
        record_security_event("memory_write", operation="update_with_history",
                              subject_id=memory_id, decision="success", source=authorization_source)
    return result


def delete_memory(memory_id, *, approved=False, authorization_source="user"):
    request = {"memory_id": memory_id}
    grant = _grant("delete_memory", request, approved, authorization_source)
    if grant is None:
        return False
    result = database.delete_memory(memory_id, authorization=grant)
    record_security_event("memory_delete", operation="delete_memory",
                          subject_id=memory_id, decision="success" if result else "not_found",
                          source=authorization_source)
    return result


def purge_memory(memory_id, *, approved=False, authorization_source="user"):
    request = {"memory_id": memory_id}
    grant = _grant("purge_memory", request, approved, authorization_source)
    if grant is None:
        return False
    result = database.purge_memory(memory_id, authorization=grant)
    record_security_event("memory_purge", operation="purge_memory",
                          subject_id=memory_id, decision="success" if result else "not_found",
                          source=authorization_source)
    return result

