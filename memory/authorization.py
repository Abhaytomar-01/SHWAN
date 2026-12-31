"""Memory-specific facade over SHWAN's trusted capability authority."""

from security.authorization import (
    AuthorizationGrant as MemoryWriteGrant,
    consume_authorization,
    request_user_approval,
    _request_maintenance_grant,
)


def request_memory_write_approval(operation, request, prompt, *, spoken_prompt=None,
                                  resource_id=None,
                                  request_id=None, strong=False, source="typed",
                                  policy_version=None):
    return request_user_approval(operation, request, prompt, spoken_prompt=spoken_prompt,
                                 resource_id=resource_id, request_id=request_id,
                                 strong=strong, source=source,
                                 policy_version=policy_version)


def request_memory_maintenance_grant(operation, request, *, resource_id=None,
                                     reason):
    return _request_maintenance_grant(operation, request, resource_id=resource_id,
                                      reason=reason)


def consume_memory_write_grant(grant, operation, request, *, resource_id=None,
                               expected_request_id=None,
                               expected_policy_version=None):
    if not isinstance(grant, MemoryWriteGrant):
        return False
    req_id = expected_request_id if expected_request_id is not None else grant.request_id
    return consume_authorization(
        grant,
        operation,
        request,
        resource_id=resource_id,
        request_id=req_id,
        policy_version=expected_policy_version,
    )

