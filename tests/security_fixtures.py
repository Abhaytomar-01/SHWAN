"""Explicit user-approved grants for isolated security regression tests."""

from unittest.mock import patch

from security.authorization import request_user_approval


def approved_grant(operation, request, *, resource_id=None, strong=False,
                   policy_version=None, source="isolated_test"):
    response = "CONFIRM" if strong else "yes"
    with patch("assistant.voice.confirm.ask", None), \
         patch("builtins.input", return_value=response):
        return request_user_approval(
            operation, request, "Approve isolated security test operation?",
            resource_id=resource_id, strong=strong,
            policy_version=policy_version, source=source,
        )
