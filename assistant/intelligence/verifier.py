"""Reusable execution-result verification and failure classification."""

from dataclasses import dataclass, field
from typing import Any, Callable

from tools.action_engine import ActionResult, ExecutionStatus
from .schemas import FailureKind, OutcomeStatus


@dataclass(frozen=True)
class VerificationResult:
    status: OutcomeStatus
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


VerifierFn = Callable[[dict[str, Any], ActionResult], VerificationResult]


def classify_failure(
    action_result: ActionResult | None = None,
    verification: VerificationResult | None = None,
    exc: BaseException | None = None,
) -> FailureKind:
    if isinstance(exc, TimeoutError):
        return FailureKind.TIMEOUT
    if isinstance(exc, (KeyboardInterrupt, InterruptedError)):
        return FailureKind.INTERRUPTED
    if isinstance(exc, MemoryError):
        return FailureKind.RESOURCE_LIMIT
    if action_result is not None and not action_result.success:
        status = action_result.status
        if status == ExecutionStatus.AUDIT_FAILURE:
            return FailureKind.AUDIT_FAILURE
        if status in (
            ExecutionStatus.NOT_APPROVED,
            ExecutionStatus.NOT_AUTHORIZED,
            ExecutionStatus.INVALID_GRANT,
            ExecutionStatus.UNKNOWN_POLICY,
        ):
            return FailureKind.AUTHORIZATION
        if status == ExecutionStatus.INVALID_ARGS:
            return FailureKind.INVALID_ARGS
        if status == ExecutionStatus.TOOL_NOT_FOUND:
            return FailureKind.MISSING_CAPABILITY
        msg = (action_result.message or "").casefold()
        if "timeout" in msg or "timed out" in msg:
            return FailureKind.TIMEOUT
        if "memory" in msg or "resource" in msg:
            return FailureKind.RESOURCE_LIMIT
        return FailureKind.TOOL_ERROR
    if verification is not None and verification.status == OutcomeStatus.FAILED:
        return FailureKind.VERIFICATION
    return FailureKind.TOOL_ERROR


class ResultVerifier:
    """Verify action outcomes using tool-specific checks or honest defaults."""

    def __init__(self):
        self._verifiers: dict[str, VerifierFn] = {}

    def register(self, tool_name: str, verifier: VerifierFn) -> None:
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("Invalid tool name for verifier.")
        if not callable(verifier):
            raise TypeError("Verifier must be callable.")
        self._verifiers[tool_name] = verifier

    def verify(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        action_result: ActionResult,
        *,
        criteria: str = "",
    ) -> VerificationResult:
        if not action_result.success:
            if action_result.status == ExecutionStatus.AUDIT_FAILURE:
                return VerificationResult(
                    status=OutcomeStatus.UNKNOWN,
                    message=action_result.message
                    or "Action executed, but mandatory post-execution audit recording failed.",
                    evidence={
                        "execution_status": action_result.status.value,
                        "handler_invoked": True,
                        "reconciliation_required": True,
                    },
                )
            return VerificationResult(
                status=OutcomeStatus.FAILED,
                message=action_result.message or "Action execution failed.",
                evidence={
                    "execution_status": action_result.status.value,
                    "handler_invoked": action_result.handler_invoked,
                },
            )

        custom = self._verifiers.get(tool_name)
        if custom is not None:
            try:
                checked = custom(arguments, action_result)
                if not isinstance(checked, VerificationResult):
                    return VerificationResult(
                        status=OutcomeStatus.UNKNOWN,
                        message="Verifier returned an invalid result; outcome is unverified.",
                    )
                return checked
            except Exception as exc:
                return VerificationResult(
                    status=OutcomeStatus.UNKNOWN,
                    message=f"Verification unavailable ({type(exc).__name__}); outcome is unverified.",
                )

        data = action_result.data
        if isinstance(data, dict):
            if data.get("verified") is True:
                return VerificationResult(
                    status=OutcomeStatus.SUCCESS,
                    message="Tool reported verified completion.",
                    evidence={"verified": True},
                )
            if data.get("verified") is False:
                note = str(data.get("verification_note") or "Outcome could not be independently verified.")
                return VerificationResult(
                    status=OutcomeStatus.UNKNOWN,
                    message=note,
                    evidence={"verified": False},
                )
            if data.get("saved_to_disk") is False and (
                "save" in criteria.casefold() or "disk" in criteria.casefold()
            ):
                return VerificationResult(
                    status=OutcomeStatus.PARTIAL,
                    message="Document created in memory but not saved to disk.",
                    evidence={"saved_to_disk": False},
                )

        return VerificationResult(
            status=OutcomeStatus.SUCCESS,
            message="Action completed without error.",
            evidence={"execution_status": action_result.status.value},
        )
