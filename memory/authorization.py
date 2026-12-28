"""Memory-specific facade over SHWAN's trusted capability authority."""

from security.authorization import (
    AuthorizationGrant as MemoryWriteGrant,
    consume_authorization,
    request_user_approval,
    _request_maintenance_grant,
)


def request_memory_write_approval(operation, request, prompt, *, spoken_prompt=None,
                                  resource_id=None,
                                  request_id=None, strong=False, source="typed"):
    return request_user_approval(operation, request, prompt, spoken_prompt=spoken_prompt,
                                 resource_id=resource_id, request_id=request_id,
                                 strong=strong, source=source)


def request_memory_maintenance_grant(operation, request, *, resource_id=None,
                                     reason):
    return _request_maintenance_grant(operation, request, resource_id=resource_id,
                                      reason=reason)


def consume_memory_write_grant(grant, operation, request, *, resource_id=None):
    return consume_authorization(grant, operation, request,
                                 resource_id=resource_id,
                                 request_id=grant.request_id if isinstance(grant, MemoryWriteGrant) else None)

