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


def get_memories(*, sensitive_access_authorization=None, limit=None):
    return database.get_memories(
        sensitive_access_authorization=sensitive_access_authorization,
        limit=limit,
    )


def get_structured_memories(
    *,
    project_id=UNSET,
    include_unscoped_with_project=False,
    limit=None,
    sensitive_access_authorization=None,
    expected_request_id=None,
    expected_policy_version=None,
):
    return database.get_structured_memories(
        project_id=project_id,
        include_unscoped_with_project=include_unscoped_with_project,
        limit=limit,
        sensitive_access_authorization=sensitive_access_authorization,
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )


def get_memories_without_embeddings():
    return database.get_memories_without_embeddings()


def authorize_sensitive_history_read(
    memory_id,
    *,
    request_id=None,
    source="typed",
    policy_version=None,
):
    """Request strong typed confirmation to read sensitive/orphan memory history."""
    mid = int(memory_id)
    request = {"memory_id": mid, "scope": "sensitive_memory_history_read"}
    return request_memory_write_approval(
        "read_sensitive_memory",
        request,
        f"Authorize reading sensitive history for memory {mid}?",
        resource_id=mid,
        request_id=request_id,
        strong=True,
        source=source,
        policy_version=policy_version,
    )


def get_memory_history(
    memory_id,
    *,
    sensitive_access_authorization=None,
    expected_request_id=None,
    expected_policy_version=None,
):
    return database.get_memory_history(
        memory_id,
        sensitive_access_authorization=sensitive_access_authorization,
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )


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
                confidence=UNSET, valid_from=UNSET, valid_until=UNSET,
                sensitivity=UNSET, embedding_model=UNSET, embedding_dim=UNSET,
                project_id=UNSET, tags=UNSET,
                authorization):
    _require_grant(authorization, "save_memory")
    try:
        return database.save_memory(
            category, content, embedding, memory_type, subject, status,
            attribute, value, source,
            confidence=confidence, valid_from=valid_from, valid_until=valid_until,
            sensitivity=sensitivity, embedding_model=embedding_model,
            embedding_dim=embedding_dim, project_id=project_id, tags=tags,
            authorization=authorization,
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


# ==========================================
# MEMORY 2.0 TRUSTED SERVICE BOUNDARY
# ==========================================

def has_v3_schema():
    return database.has_v3_schema()


def migrate_to_v3(*, authorization, backup_path=None):
    from memory.v2 import schema_v3

    _require_grant(authorization, "migrate_memory_schema_v3")
    return schema_v3.migrate_to_v3(authorization=authorization, backup_path=backup_path)


def soft_delete_memory(memory_id, *, authorization):
    _require_grant(authorization, "soft_delete_memory")
    try:
        return database.soft_delete_memory(memory_id, authorization=authorization)
    except Exception:
        _failed(authorization, "soft_delete_memory")
        raise


def restore_memory(memory_id, *, authorization):
    _require_grant(authorization, "restore_memory")
    try:
        return database.restore_memory(memory_id, authorization=authorization)
    except Exception:
        _failed(authorization, "restore_memory")
        raise


def resolve_memory_conflict(keep_id, supersede_ids, *, authorization):
    _require_grant(authorization, "resolve_memory_conflict")
    try:
        return database.resolve_memory_conflict(
            keep_id, supersede_ids, authorization=authorization
        )
    except Exception:
        _failed(authorization, "resolve_memory_conflict")
        raise


def get_projects(*, status=None):
    return database.get_projects(status=status)


def save_project(name, description=None, *, status="active", metadata=None,
                 project_id=None, authorization):
    _require_grant(authorization, "save_project")
    try:
        return database.save_project(
            name, description, status=status, metadata=metadata,
            project_id=project_id, authorization=authorization,
        )
    except Exception:
        _failed(authorization, "save_project")
        raise


def update_project(project_id, *, name=UNSET, description=UNSET,
                   status=UNSET, metadata=UNSET, authorization):
    _require_grant(authorization, "update_project")
    try:
        return database.update_project(
            project_id, name=name, description=description,
            status=status, metadata=metadata, authorization=authorization,
        )
    except Exception:
        _failed(authorization, "update_project")
        raise


def purge_project(project_id, *, cascade_memories=False,
                  cascade_episodes=False, authorization):
    _require_grant(authorization, "purge_project")
    try:
        return database.purge_project(
            project_id, cascade_memories=cascade_memories,
            cascade_episodes=cascade_episodes, authorization=authorization,
        )
    except Exception:
        _failed(authorization, "purge_project")
        raise


def get_episodes(
    *,
    project_id=None,
    task_run_id=None,
    status="active",
    limit=100,
    sensitive_access_authorization=None,
):
    return database.get_episodes(
        project_id=project_id,
        task_run_id=task_run_id,
        status=status,
        limit=limit,
        sensitive_access_authorization=sensitive_access_authorization,
    )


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
    authorization,
):
    _require_grant(authorization, "save_episode_with_links")
    try:
        return database.save_episode_with_task_link(
            summary, event_type, source=source, confidence=confidence,
            sensitivity=sensitivity, project_id=project_id,
            task_run_id=task_run_id, provenance=provenance,
            dedup_key_basis=dedup_key_basis, episode_id=episode_id,
            authorization=authorization,
        )
    except Exception:
        _failed(authorization, "save_episode_with_links")
        raise


def save_episode(summary, event_type, *, source="user_approved", confidence=0.7,
                 sensitivity="normal", project_id=None, task_run_id=None,
                 provenance=None, dedup_key_basis=None, episode_id=None,
                 authorization):
    _require_grant(authorization, "save_episode")
    try:
        return database.save_episode(
            summary, event_type, source=source, confidence=confidence,
            sensitivity=sensitivity, project_id=project_id,
            task_run_id=task_run_id, provenance=provenance,
            dedup_key_basis=dedup_key_basis, episode_id=episode_id,
            authorization=authorization,
        )
    except Exception:
        _failed(authorization, "save_episode")
        raise


def archive_episode(episode_id, *, authorization):
    _require_grant(authorization, "archive_episode")
    try:
        return database.archive_episode(episode_id, authorization=authorization)
    except Exception:
        _failed(authorization, "archive_episode")
        raise


def purge_episode(episode_id, *, authorization):
    _require_grant(authorization, "purge_episode")
    try:
        return database.purge_episode(episode_id, authorization=authorization)
    except Exception:
        _failed(authorization, "purge_episode")
        raise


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
    return database.get_memory_links(
        source_type=source_type, source_id=source_id,
        target_type=target_type, target_id=target_id,
        relation_type=relation_type, status=status,
        sensitive_access_authorization=sensitive_access_authorization,
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )


def create_memory_link(source_type, source_id, target_type, target_id,
                       relation_type, *, provenance=None, confidence=None,
                       authorization):
    _require_grant(authorization, "create_memory_link")
    try:
        return database.create_memory_link(
            source_type, source_id, target_type, target_id, relation_type,
            provenance=provenance, confidence=confidence,
            authorization=authorization,
        )
    except Exception:
        _failed(authorization, "create_memory_link")
        raise


def archive_memory_link(link_id, *, authorization):
    _require_grant(authorization, "archive_memory_link")
    try:
        return database.archive_memory_link(link_id, authorization=authorization)
    except Exception:
        _failed(authorization, "archive_memory_link")
        raise


def authorize_sensitive_memory_read(
    query,
    *,
    request_id=None,
    source="typed",
    policy_version=None,
):
    """Request strong typed confirmation for sensitive/restricted memory recall."""
    from memory.v2.retrieval import sensitive_query_request

    request = sensitive_query_request(query)
    return request_memory_write_approval(
        "read_sensitive_memory",
        request,
        "Authorize reading sensitive personal memories for this query?",
        resource_id=None,
        request_id=request_id,
        strong=True,
        source=source,
        policy_version=policy_version,
    )


def retrieve_memories_unified(
    query,
    *,
    memories=None,
    episodes=None,
    projects=None,
    links=None,
    semantic_scores=None,
    active_project_id=None,
    sensitive_access_authorization=None,
    expected_request_id=None,
    expected_policy_version=None,
    limit=5,
    min_score=0.2,
    now=None,
):
    """Trusted service entry point for unified Memory 2.0 retrieval.

    Consumes a query-bound sensitive-read grant ONCE at this boundary before
    reading sensitive/restricted rows from SQLite. When no grant is passed,
    SQL pre-filtering prevents sensitive/restricted rows from even being
    decrypted.
    """
    from memory.v2.retrieval import _consume_sensitive_read_grant, retrieve_unified

    internal_auth = None
    if sensitive_access_authorization is not None:
        if not _consume_sensitive_read_grant(
            sensitive_access_authorization,
            query,
            expected_request_id=expected_request_id,
            expected_policy_version=expected_policy_version,
        ):
            raise PermissionError(
                "A valid, single-use authorization grant is required to read sensitive memories."
            )
        internal_auth = database._PREVERIFIED_SENSITIVE_READ

    if memories is None:
        memories = get_structured_memories(
            project_id=active_project_id if active_project_id is not None else UNSET,
            include_unscoped_with_project=True,
            sensitive_access_authorization=internal_auth,
        )
    if episodes is None:
        episodes = get_episodes(sensitive_access_authorization=internal_auth)
    if projects is None:
        projects = get_projects()
    if links is None:
        links = get_memory_links(sensitive_access_authorization=internal_auth)
    return retrieve_unified(
        query,
        memories=memories,
        episodes=episodes,
        projects=projects,
        links=links,
        semantic_scores=semantic_scores,
        active_project_id=active_project_id,
        sensitive_access_authorization=internal_auth,
        limit=limit,
        min_score=min_score,
        now=now,
    )


def apply_consolidation(proposal, *, authorization):
    """Trusted service entry point for single-transaction atomic consolidation."""
    _require_grant(authorization, "consolidate_memories")
    try:
        return database.apply_consolidation_atomic(proposal, authorization=authorization)
    except Exception:
        _failed(authorization, "consolidate_memories")
        raise

