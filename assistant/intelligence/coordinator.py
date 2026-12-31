"""Dependency-aware execution coordinator for Intelligence 2.0.

The planner decides what should happen.
This coordinator schedules subtasks in dependency order, verifies outcomes,
persists state, handles safe retries/replanning, and routes every action
through ActionEngine and the governance layer.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
from typing import Any, Callable
from uuid import uuid4

from security.audit import record_security_event
from tools.action_engine import ActionResult, ExecutionStatus
from tools.permissions import PermissionLevel, PermissionStatus
from .schemas import (
    FailureKind,
    OutcomeStatus,
    PlanValidationError,
    StructuredTask,
    Subtask,
    _topological_sort,
)
from .verifier import ResultVerifier, VerificationResult, classify_failure


RETRYABLE_FAILURES = frozenset({FailureKind.TOOL_ERROR, FailureKind.TIMEOUT})
AUTH_FAILURES = frozenset({
    ExecutionStatus.NOT_APPROVED,
    ExecutionStatus.NOT_AUTHORIZED,
    ExecutionStatus.INVALID_GRANT,
    ExecutionStatus.UNKNOWN_POLICY,
})


@dataclass(frozen=True)
class _ParallelEligibility:
    eligible: bool
    policy_error: bool = False
    reason: str = ""


@dataclass
class ExecutionReport:
    task: StructuredTask
    outcome: OutcomeStatus
    records: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    needs_user_message: str = ""


ReplanFn = Callable[[StructuredTask, list[dict[str, Any]]], StructuredTask | None]


def _condition_met(condition: str | None, by_id: dict[str, Subtask]) -> bool:
    if not condition:
        return True
    parts = condition.split(":", 1)
    if len(parts) != 2:
        return False
    dep_id, expected = parts[0].strip(), parts[1].strip().casefold()
    dep = by_id.get(dep_id)
    if dep is None:
        return False
    if expected in ("success", "completed"):
        return dep.status == "completed"
    if expected == "failed":
        return dep.status == "failed"
    if expected == "not_failed":
        return dep.status in ("completed", "skipped")
    if expected == "unknown":
        return dep.status == "unknown"
    return False


def _resolve_arguments(arguments: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    """Resolve simple placeholder references like '$s1.summary' from completed outputs."""
    def _resolve(val: Any) -> Any:
        if isinstance(val, str) and val.startswith("$") and "." in val:
            ref = val[1:]
            step_id, key = ref.split(".", 1)
            data = artifacts.get(step_id)
            if isinstance(data, dict) and key in data:
                return data[key]
        if isinstance(val, dict):
            return {k: _resolve(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_resolve(item) for item in val]
        return val

    return {k: _resolve(v) for k, v in arguments.items()}


class TaskCoordinator:
    def __init__(
        self,
        action_engine,
        permission_manager,
        verifier: ResultVerifier | None = None,
        task_store=None,
        *,
        max_replans: int = 1,
        max_workers: int = 3,
    ):
        self.action_engine = action_engine
        self.permission_manager = permission_manager
        self.verifier = verifier or ResultVerifier()
        self.task_store = task_store
        self.max_replans = max(0, max_replans)
        self.max_workers = max(1, max_workers)
        self._state_lock = threading.RLock()

    def _persist(self, task: StructuredTask) -> None:
        if self.task_store is not None:
            with self._state_lock:
                self.task_store.save_task(task)

    def _check_parallel_eligibility(self, subtask: Subtask) -> _ParallelEligibility:
        if not subtask.idempotent:
            return _ParallelEligibility(False, reason="not_idempotent")
        tool = self.action_engine.registry.get(subtask.tool_name)
        if tool is None or tool.permission_level != PermissionLevel.SAFE:
            return _ParallelEligibility(False, reason="not_safe_or_missing")
        with self._state_lock:
            subtask.request_id = subtask.request_id or uuid4().hex
            req_id = subtask.request_id
        try:
            decision = self.permission_manager.evaluate(
                tool.permission_level, tool.risk,
                operation=subtask.tool_name, request_id=req_id,
            )
        except Exception:
            return _ParallelEligibility(
                False, policy_error=True, reason="policy_evaluation_error"
            )
        return _ParallelEligibility(
            eligible=(decision.status == PermissionStatus.ALLOWED),
            reason=decision.status.value if isinstance(decision.status, PermissionStatus) else "unknown_policy",
        )

    def _can_run_in_parallel(self, subtask: Subtask) -> bool:
        return self._check_parallel_eligibility(subtask).eligible

    def _run_one(
        self,
        task: StructuredTask,
        subtask: Subtask,
        artifacts: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Execute and verify one subtask. Returns (record, stop_workflow)."""
        resolved_args = _resolve_arguments(subtask.arguments, artifacts)
        subtask.request_id = subtask.request_id or uuid4().hex

        tool = self.action_engine.registry.get(subtask.tool_name)
        if tool is None:
            subtask.status = "failed"
            subtask.failure_kind = FailureKind.MISSING_CAPABILITY.value
            subtask.failure_message = f"Tool '{subtask.tool_name}' is not registered."
            subtask.verification_status = OutcomeStatus.FAILED.value
            self._persist(task)
            return {
                "subtask_id": subtask.subtask_id,
                "tool": subtask.tool_name,
                "status": ExecutionStatus.TOOL_NOT_FOUND.value,
                "verification_status": OutcomeStatus.FAILED.value,
                "failure_kind": subtask.failure_kind,
                "message": subtask.failure_message,
                "request_id": subtask.request_id,
            }, False

        # Core-owned policy check (fail closed). The planner never mints grants.
        try:
            decision = self.permission_manager.evaluate(
                tool.permission_level, tool.risk,
                operation=subtask.tool_name, request_id=subtask.request_id,
            )
        except Exception:
            subtask.status = "failed"
            subtask.failure_kind = FailureKind.AUTHORIZATION.value
            subtask.failure_message = "Permission evaluation failed. Action blocked."
            subtask.verification_status = OutcomeStatus.FAILED.value
            self._persist(task)
            return {
                "subtask_id": subtask.subtask_id,
                "tool": subtask.tool_name,
                "status": ExecutionStatus.UNKNOWN_POLICY.value,
                "verification_status": OutcomeStatus.FAILED.value,
                "failure_kind": FailureKind.AUTHORIZATION.value,
                "message": subtask.failure_message,
                "request_id": subtask.request_id,
            }, True
        grant = None
        if decision.status != PermissionStatus.ALLOWED:
            grant = self.action_engine.request_approval(
                subtask.tool_name, resolved_args, request_id=subtask.request_id
            )
            if grant is None:
                subtask.status = "failed"
                subtask.failure_kind = FailureKind.AUTHORIZATION.value
                subtask.failure_message = "User did not approve this action."
                subtask.verification_status = OutcomeStatus.FAILED.value
                self._persist(task)
                return {
                    "subtask_id": subtask.subtask_id,
                    "tool": subtask.tool_name,
                    "status": ExecutionStatus.NOT_APPROVED.value,
                    "verification_status": OutcomeStatus.FAILED.value,
                    "failure_kind": FailureKind.AUTHORIZATION.value,
                    "message": subtask.failure_message,
                    "request_id": subtask.request_id,
                }, True
            subtask.request_id = grant.request_id

        max_attempts = 1 + (subtask.max_retries if subtask.idempotent else 0)
        last_record: dict[str, Any] = {}
        while subtask.attempts < max_attempts:
            subtask.attempts += 1
            subtask.status = "running"
            self._persist(task)
            try:
                result: ActionResult = self.action_engine.execute(
                    subtask.tool_name,
                    resolved_args,
                    approval_grant=grant,
                    request_id=subtask.request_id,
                )
                grant = None  # Never reuse a grant across retry attempts.
                if result.request_id:
                    with self._state_lock:
                        subtask.request_id = result.request_id
            except KeyboardInterrupt:
                subtask.status = "unknown" if not subtask.idempotent else "pending"
                subtask.failure_kind = FailureKind.INTERRUPTED.value
                subtask.failure_message = "Operation interrupted before completion."
                task.status = "interrupted"
                self._persist(task)
                raise

            verification: VerificationResult = self.verifier.verify(
                subtask.tool_name, resolved_args, result,
                criteria=subtask.verification_criteria,
            )
            subtask.verification_status = verification.status.value
            subtask.verification_message = verification.message

            if result.status == ExecutionStatus.AUDIT_FAILURE:
                with self._state_lock:
                    subtask.status = "unknown"
                    subtask.failure_kind = FailureKind.AUDIT_FAILURE.value
                    subtask.failure_message = result.message
                    subtask.verification_status = OutcomeStatus.UNKNOWN.value
                    subtask.verification_message = verification.message
                self._persist(task)
                return {
                    "subtask_id": subtask.subtask_id,
                    "tool": subtask.tool_name,
                    "status": ExecutionStatus.AUDIT_FAILURE.value,
                    "handler_invoked": True,
                    "reconciliation_required": True,
                    "verification_status": OutcomeStatus.UNKNOWN.value,
                    "verification_message": verification.message,
                    "failure_kind": FailureKind.AUDIT_FAILURE.value,
                    "message": result.message,
                    "request_id": subtask.request_id,
                }, True

            if result.success and verification.status == OutcomeStatus.SUCCESS:
                with self._state_lock:
                    subtask.status = "completed"
                    subtask.result_data = result.data
                    subtask.failure_kind = ""
                    subtask.failure_message = ""
                    artifacts[subtask.subtask_id] = result.data
                self._persist(task)
                return {
                    "subtask_id": subtask.subtask_id,
                    "tool": subtask.tool_name,
                    "status": result.status.value,
                    "verification_status": verification.status.value,
                    "verification_message": verification.message,
                    "data": result.data,
                    "request_id": subtask.request_id,
                }, False

            if result.success and verification.status == OutcomeStatus.PARTIAL:
                with self._state_lock:
                    subtask.status = "completed"
                    subtask.result_data = result.data
                    artifacts[subtask.subtask_id] = result.data
                self._persist(task)
                return {
                    "subtask_id": subtask.subtask_id,
                    "tool": subtask.tool_name,
                    "status": OutcomeStatus.PARTIAL.value,
                    "verification_status": verification.status.value,
                    "verification_message": verification.message,
                    "data": result.data,
                    "request_id": subtask.request_id,
                }, False

            if result.success and verification.status == OutcomeStatus.UNKNOWN:
                with self._state_lock:
                    subtask.status = "unknown"
                    subtask.result_data = result.data
                    artifacts[subtask.subtask_id] = result.data
                self._persist(task)
                return {
                    "subtask_id": subtask.subtask_id,
                    "tool": subtask.tool_name,
                    "status": OutcomeStatus.UNKNOWN.value,
                    "verification_status": verification.status.value,
                    "verification_message": verification.message,
                    "data": result.data,
                    "request_id": subtask.request_id,
                }, False

            failure_kind = classify_failure(result, verification)
            subtask.failure_kind = failure_kind.value
            subtask.failure_message = verification.message or result.message
            subtask.status = "failed"
            last_record = {
                "subtask_id": subtask.subtask_id,
                "tool": subtask.tool_name,
                "status": result.status.value,
                "verification_status": verification.status.value,
                "verification_message": verification.message,
                "failure_kind": failure_kind.value,
                "message": subtask.failure_message,
                "request_id": subtask.request_id,
            }
            self._persist(task)

            # Never retry authorization failures, non-idempotent steps, or non-retryable kinds.
            if result.status in AUTH_FAILURES or failure_kind == FailureKind.AUTHORIZATION:
                return last_record, True
            if not subtask.idempotent or failure_kind not in RETRYABLE_FAILURES:
                return last_record, False
            # Safe to retry idempotent SAFE tool; if approval was required we cannot auto-retry.
            if decision.status != PermissionStatus.ALLOWED:
                return last_record, False

        return last_record, False

    def execute_task(
        self,
        task: StructuredTask,
        *,
        replan_fn: ReplanFn | None = None,
    ) -> ExecutionReport:
        task.status = "running"
        self._persist(task)
        record_security_event(
            "task_execution_started",
            operation=task.request_kind,
            request_id=task.task_id,
            decision="started",
            source=task.provenance,
        )

        records: list[dict[str, Any]] = []
        artifacts: dict[str, Any] = {
            s.subtask_id: s.result_data
            for s in task.subtasks
            if s.status in ("completed", "unknown") and s.result_data is not None
        }
        needs_user_message = ""
        auth_stopped = False

        try:
            while True:
                ordered = task.topological_order()
                by_id = {s.subtask_id: s for s in ordered}

                # Do not blindly re-execute non-idempotent unknown subtasks from an interrupted run
                # or any subtask whose post-execution audit failed.
                for sub in ordered:
                    if sub.status == "unknown" and sub.failure_kind == FailureKind.AUDIT_FAILURE.value:
                        task.status = "requires_input"
                        needs_user_message = (
                            f"Subtask '{sub.subtask_id}' ({sub.tool_name}) already executed, "
                            f"but mandatory post-execution audit recording failed. Please "
                            f"reconcile its actual state before retrying."
                        )
                        self._persist(task)
                        return ExecutionReport(task, OutcomeStatus.REQUIRES_USER_INPUT, records, artifacts, needs_user_message)
                    if sub.status == "unknown" and not sub.idempotent and sub.failure_kind == FailureKind.INTERRUPTED.value:
                        task.status = "requires_input"
                        needs_user_message = (
                            f"Subtask '{sub.subtask_id}' ({sub.tool_name}) was interrupted "
                            f"before completion. Please confirm whether it already took effect "
                            f"before retrying."
                        )
                        self._persist(task)
                        return ExecutionReport(task, OutcomeStatus.REQUIRES_USER_INPUT, records, artifacts, needs_user_message)

                # Block dependents whose prerequisites failed or were blocked,
                # unless the subtask explicitly handles a failed prerequisite.
                progressed = False
                ready: list[Subtask] = []
                for sub in ordered:
                    if sub.status != "pending":
                        continue
                    dep_states = [by_id[d].status for d in sub.depends_on]
                    handles_failure = bool(
                        sub.condition and sub.condition.split(":", 1)[-1].strip().casefold() == "failed"
                    )
                    if handles_failure and all(
                        st in ("completed", "skipped", "unknown", "failed", "blocked")
                        for st in dep_states
                    ):
                        if _condition_met(sub.condition, by_id):
                            ready.append(sub)
                        else:
                            sub.status = "skipped"
                            self._persist(task)
                            records.append({
                                "subtask_id": sub.subtask_id,
                                "tool": sub.tool_name,
                                "status": "skipped",
                                "message": f"Condition not met: {sub.condition}",
                            })
                            progressed = True
                        continue
                    if any(st in ("failed", "blocked") for st in dep_states):
                        sub.status = "blocked"
                        sub.failure_kind = FailureKind.DEPENDENCY.value
                        sub.failure_message = "Prerequisite subtask failed."
                        self._persist(task)
                        records.append({
                            "subtask_id": sub.subtask_id,
                            "tool": sub.tool_name,
                            "status": "blocked",
                            "failure_kind": FailureKind.DEPENDENCY.value,
                            "message": sub.failure_message,
                        })
                        progressed = True
                        continue
                    if all(st in ("completed", "skipped", "unknown") for st in dep_states):
                        if not _condition_met(sub.condition, by_id):
                            sub.status = "skipped"
                            self._persist(task)
                            records.append({
                                "subtask_id": sub.subtask_id,
                                "tool": sub.tool_name,
                                "status": "skipped",
                                "message": f"Condition not met: {sub.condition}",
                            })
                            progressed = True
                            continue
                        ready.append(sub)

                if not ready:
                    if progressed:
                        continue
                    break

                # Safe parallel batch only for independent, idempotent, SAFE/ALLOWED subtasks.
                # Policy evaluation errors fail closed and never fall through to unverified execution.
                parallel_batch: list[Subtask] = []
                for candidate in ready:
                    elig = self._check_parallel_eligibility(candidate)
                    if elig.policy_error:
                        with self._state_lock:
                            candidate.status = "failed"
                            candidate.failure_kind = FailureKind.AUTHORIZATION.value
                            candidate.failure_message = (
                                "Permission evaluation failed during scheduling. Action blocked."
                            )
                            candidate.verification_status = OutcomeStatus.FAILED.value
                        self._persist(task)
                        records.append({
                            "subtask_id": candidate.subtask_id,
                            "tool": candidate.tool_name,
                            "status": ExecutionStatus.UNKNOWN_POLICY.value,
                            "verification_status": OutcomeStatus.FAILED.value,
                            "failure_kind": FailureKind.AUTHORIZATION.value,
                            "message": candidate.failure_message,
                            "request_id": candidate.request_id,
                        })
                        auth_stopped = True
                        break
                    if elig.eligible:
                        parallel_batch.append(candidate)
                if auth_stopped:
                    break
                if len(parallel_batch) >= 2:
                    with ThreadPoolExecutor(max_workers=min(self.max_workers, len(parallel_batch))) as pool:
                        future_map = {
                            pool.submit(self._run_one, task, sub, artifacts): sub
                            for sub in parallel_batch
                        }
                        for fut, sub in future_map.items():
                            try:
                                rec, stop = fut.result()
                            except Exception as exc:
                                kind = classify_failure(exc=exc)
                                with self._state_lock:
                                    sub.status = "failed"
                                    sub.failure_kind = kind.value
                                    sub.failure_message = f"Worker error: {type(exc).__name__}"
                                self._persist(task)
                                rec = {
                                    "subtask_id": sub.subtask_id,
                                    "tool": sub.tool_name,
                                    "status": ExecutionStatus.FAILED.value,
                                    "verification_status": OutcomeStatus.FAILED.value,
                                    "failure_kind": kind.value,
                                    "message": sub.failure_message,
                                    "request_id": sub.request_id,
                                }
                                stop = False
                            records.append(rec)
                            if stop:
                                auth_stopped = True
                    if auth_stopped:
                        break
                    continue

                # Sequential execution for approval-gated or non-idempotent steps.
                sub = ready[0]
                rec, stop = self._run_one(task, sub, artifacts)
                records.append(rec)
                if stop:
                    auth_stopped = True
                    break

                # Optional replan on recoverable non-auth failure.
                if (
                    sub.status == "failed"
                    and replan_fn is not None
                    and task.replan_count < self.max_replans
                    and sub.failure_kind != FailureKind.AUTHORIZATION.value
                ):
                    task.replan_count += 1
                    try:
                        updated = replan_fn(task, records)
                    except Exception:
                        updated = None
                    if updated is not None and updated.subtasks:
                        preserved_by_id = {
                            s.subtask_id: s for s in task.subtasks
                            if s.status in ("completed", "unknown", "failed")
                        }
                        merged: list[Subtask] = []
                        seen_ids: set[str] = set()
                        for s in task.subtasks:
                            if s.subtask_id in preserved_by_id:
                                merged.append(preserved_by_id[s.subtask_id])
                                seen_ids.add(s.subtask_id)
                        for candidate in updated.subtasks:
                            if candidate.subtask_id in seen_ids:
                                continue
                            merged.append(candidate)
                            seen_ids.add(candidate.subtask_id)
                        try:
                            _topological_sort(merged)
                        except PlanValidationError:
                            # Reject invalid/cyclic replans without corrupting task state.
                            continue
                        task.subtasks = tuple(merged)
                        self._persist(task)
                        continue
        except KeyboardInterrupt:
            task.status = "interrupted"
            self._persist(task)
            return ExecutionReport(
                task, OutcomeStatus.REQUIRES_USER_INPUT, records, artifacts,
                "Task interrupted. Completed steps are saved and will not be repeated.",
            )

        outcome = self._compute_outcome(task, records, auth_stopped=auth_stopped)
        task.status = {
            OutcomeStatus.SUCCESS: "completed",
            OutcomeStatus.FAILED: "failed",
            OutcomeStatus.PARTIAL: "partial",
            OutcomeStatus.UNKNOWN: "unknown",
            OutcomeStatus.REQUIRES_USER_INPUT: "requires_input",
        }[outcome]
        self._persist(task)
        record_security_event(
            "task_execution_finished",
            operation=task.request_kind,
            request_id=task.task_id,
            decision=outcome.value,
            source=task.provenance,
        )
        return ExecutionReport(task, outcome, records, artifacts, needs_user_message)

    @staticmethod
    def _compute_outcome(
        task: StructuredTask,
        records: list[dict[str, Any]],
        *,
        auth_stopped: bool = False,
    ) -> OutcomeStatus:
        statuses = [s.status for s in task.subtasks]
        executed_verifications = [r.get("verification_status") for r in records if r.get("verification_status")]
        completed = sum(1 for st in statuses if st == "completed")
        failed = sum(1 for st in statuses if st in ("failed", "blocked"))
        unknown = sum(1 for st in statuses if st == "unknown")
        partial_verified = any(v == OutcomeStatus.PARTIAL.value for v in executed_verifications)

        if any(
            s.status == "unknown" and s.failure_kind == FailureKind.AUDIT_FAILURE.value
            for s in task.subtasks
        ):
            return OutcomeStatus.REQUIRES_USER_INPUT
        if auth_stopped and completed == 0:
            return OutcomeStatus.FAILED
        if completed > 0 and (failed > 0 or unknown > 0 or partial_verified):
            return OutcomeStatus.PARTIAL
        if unknown > 0 and failed == 0:
            return OutcomeStatus.UNKNOWN
        if failed > 0 and completed == 0:
            return OutcomeStatus.FAILED
        if all(st in ("completed", "skipped") for st in statuses):
            return OutcomeStatus.PARTIAL if partial_verified else OutcomeStatus.SUCCESS
        return OutcomeStatus.PARTIAL
