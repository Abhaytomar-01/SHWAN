"""Strict parsing, validation, and structured task representation.

The model is an untrusted planner. Its output is data, never executable code.
Supports both v1 `steps` plans and v2 dependency-aware `subtasks` plans.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any
from uuid import uuid4


class OutcomeStatus(Enum):
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"
    UNKNOWN = "unknown"
    REQUIRES_USER_INPUT = "requires_user_input"


class FailureKind(Enum):
    AUTHORIZATION = "authorization"
    INVALID_ARGS = "invalid_args"
    MISSING_CAPABILITY = "missing_capability"
    TOOL_ERROR = "tool_error"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"
    DEPENDENCY = "dependency"
    VERIFICATION = "verification"
    RESOURCE_LIMIT = "resource_limit"
    AUDIT_FAILURE = "audit_failure"


class RequestKind(Enum):
    SIMPLE_QUESTION = "simple_question"
    INFO_RETRIEVAL = "info_retrieval"
    SINGLE_ACTION = "single_action"
    MULTI_STEP = "multi_step"
    CONDITIONAL = "conditional"
    NEEDS_CLARIFICATION = "needs_clarification"
    NEEDS_APPROVAL = "needs_approval"
    UNSUPPORTED = "unsupported"


VALID_SUBTASK_STATUSES = frozenset({
    "pending", "running", "completed", "failed",
    "skipped", "blocked", "requires_input", "unknown",
})
VALID_TASK_STATUSES = frozenset({
    "pending", "running", "completed", "partial", "failed",
    "interrupted", "requires_input", "cancelled", "unknown",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class PlannedAction:
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Subtask:
    subtask_id: str
    description: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    condition: str | None = None
    expected_outcome: str = ""
    verification_criteria: str = ""
    failure_conditions: tuple[str, ...] = ()
    idempotent: bool = False
    max_retries: int = 0
    required_permission: str | None = None
    required_risk: str | None = None
    status: str = "pending"
    result_data: Any = None
    verification_status: str = ""
    verification_message: str = ""
    failure_kind: str = ""
    failure_message: str = ""
    attempts: int = 0
    request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtask_id": self.subtask_id,
            "description": self.description,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "depends_on": list(self.depends_on),
            "condition": self.condition,
            "expected_outcome": self.expected_outcome,
            "verification_criteria": self.verification_criteria,
            "failure_conditions": list(self.failure_conditions),
            "idempotent": self.idempotent,
            "max_retries": self.max_retries,
            "required_permission": self.required_permission,
            "required_risk": self.required_risk,
            "status": self.status,
            "result_data": self.result_data,
            "verification_status": self.verification_status,
            "verification_message": self.verification_message,
            "failure_kind": self.failure_kind,
            "failure_message": self.failure_message,
            "attempts": self.attempts,
            "request_id": self.request_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Subtask":
        return cls(
            subtask_id=str(data["subtask_id"]),
            description=str(data.get("description", "")),
            tool_name=str(data["tool_name"]),
            arguments=dict(data.get("arguments") or {}),
            depends_on=tuple(str(d) for d in (data.get("depends_on") or ())),
            condition=data.get("condition"),
            expected_outcome=str(data.get("expected_outcome", "")),
            verification_criteria=str(data.get("verification_criteria", "")),
            failure_conditions=tuple(str(f) for f in (data.get("failure_conditions") or ())),
            idempotent=bool(data.get("idempotent", False)),
            max_retries=max(0, min(2, int(data.get("max_retries", 0)))),
            required_permission=data.get("required_permission"),
            required_risk=data.get("required_risk"),
            status=str(data.get("status", "pending")),
            result_data=data.get("result_data"),
            verification_status=str(data.get("verification_status", "")),
            verification_message=str(data.get("verification_message", "")),
            failure_kind=str(data.get("failure_kind", "")),
            failure_message=str(data.get("failure_message", "")),
            attempts=max(0, int(data.get("attempts", 0))),
            request_id=data.get("request_id"),
        )


@dataclass
class StructuredTask:
    task_id: str
    original_objective: str
    normalized_objective: str
    request_kind: str
    subtasks: tuple[Subtask, ...]
    status: str = "pending"
    provenance: str = "text"
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    replan_count: int = 0
    parent_task_id: str | None = None
    context_refs: dict[str, Any] = field(default_factory=dict)

    def get_subtask(self, subtask_id: str) -> Subtask | None:
        return next((s for s in self.subtasks if s.subtask_id == subtask_id), None)

    def topological_order(self) -> list[Subtask]:
        return _topological_sort(self.subtasks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "original_objective": self.original_objective,
            "normalized_objective": self.normalized_objective,
            "request_kind": self.request_kind,
            "subtasks": [s.to_dict() for s in self.subtasks],
            "status": self.status,
            "provenance": self.provenance,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "replan_count": self.replan_count,
            "parent_task_id": self.parent_task_id,
            "context_refs": dict(self.context_refs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuredTask":
        subtasks = tuple(Subtask.from_dict(item) for item in (data.get("subtasks") or ()))
        return cls(
            task_id=str(data["task_id"]),
            original_objective=str(data.get("original_objective", "")),
            normalized_objective=str(data.get("normalized_objective", "")),
            request_kind=str(data.get("request_kind", RequestKind.MULTI_STEP.value)),
            subtasks=subtasks,
            status=str(data.get("status", "pending")),
            provenance=str(data.get("provenance", "text")),
            created_at=str(data.get("created_at", _utc_now())),
            updated_at=str(data.get("updated_at", _utc_now())),
            replan_count=max(0, int(data.get("replan_count", 0))),
            parent_task_id=data.get("parent_task_id"),
            context_refs=dict(data.get("context_refs") or {}),
        )


@dataclass(frozen=True)
class TaskPlan:
    kind: str
    response: str = ""
    actions: tuple[PlannedAction, ...] = ()
    request_kind: str = ""
    task: StructuredTask | None = None


class PlanValidationError(ValueError):
    pass


def _topological_sort(subtasks: tuple[Subtask, ...] | list[Subtask]) -> list[Subtask]:
    by_id: dict[str, Subtask] = {}
    for task in subtasks:
        if not task.subtask_id or task.subtask_id in by_id:
            raise PlanValidationError(f"Duplicate or empty subtask id: {task.subtask_id!r}")
        by_id[task.subtask_id] = task

    indegree: dict[str, int] = {tid: 0 for tid in by_id}
    dependents: dict[str, list[str]] = {tid: [] for tid in by_id}
    for task in subtasks:
        seen: set[str] = set()
        for dep in task.depends_on:
            if dep == task.subtask_id:
                raise PlanValidationError(f"Subtask '{task.subtask_id}' cannot depend on itself.")
            if dep not in by_id:
                raise PlanValidationError(
                    f"Subtask '{task.subtask_id}' references unknown dependency '{dep}'."
                )
            if dep in seen:
                continue
            seen.add(dep)
            indegree[task.subtask_id] += 1
            dependents[dep].append(task.subtask_id)

    queue = deque(task.subtask_id for task in subtasks if indegree[task.subtask_id] == 0)
    ordered: list[Subtask] = []
    while queue:
        current = queue.popleft()
        ordered.append(by_id[current])
        for nxt in dependents[current]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(subtasks):
        raise PlanValidationError("Task plan contains cyclic dependencies.")
    return ordered


def _validate_arguments_json(arguments: Any, label: str) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise PlanValidationError(f"{label} arguments must be an object.")
    try:
        json.dumps(arguments, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PlanValidationError(f"{label} arguments are not JSON-safe.") from exc
    return arguments


def _validate_request_kind(raw_kind: Any, default: str) -> str:
    if isinstance(raw_kind, str) and raw_kind in {k.value for k in RequestKind}:
        return raw_kind
    return default


def _build_subtasks_from_v2(raw_subtasks: Any, max_steps: int) -> tuple[Subtask, ...]:
    if not isinstance(raw_subtasks, list) or not raw_subtasks:
        raise PlanValidationError("A structured tool plan must contain at least one subtask.")
    if len(raw_subtasks) > max_steps:
        raise PlanValidationError(f"The plan exceeds the {max_steps}-step limit.")
    built: list[Subtask] = []
    for index, item in enumerate(raw_subtasks, start=1):
        if not isinstance(item, dict):
            raise PlanValidationError(f"Subtask {index} must be an object.")
        subtask_id = item.get("id") or item.get("subtask_id") or f"s{index}"
        if not isinstance(subtask_id, str) or not subtask_id.strip():
            raise PlanValidationError(f"Subtask {index} has an invalid id.")
        tool_name = item.get("tool") or item.get("tool_name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise PlanValidationError(f"Subtask {index} has an invalid tool name.")
        arguments = _validate_arguments_json(item.get("arguments", {}), f"Subtask {index}")
        raw_deps = item.get("depends_on", [])
        if raw_deps is None:
            raw_deps = []
        if not isinstance(raw_deps, list) or any(not isinstance(d, str) or not d.strip() for d in raw_deps):
            raise PlanValidationError(f"Subtask {index} depends_on must be a list of strings.")
        deps = tuple(dict.fromkeys(d.strip() for d in raw_deps))
        condition = item.get("condition")
        if condition is not None and (not isinstance(condition, str) or not condition.strip()):
            raise PlanValidationError(f"Subtask {index} has an invalid condition.")
        idempotent = bool(item.get("idempotent", False))
        raw_retries = item.get("max_retries", 0)
        if type(raw_retries) is not int:
            raw_retries = 0
        # Non-idempotent steps must never retry automatically.
        max_retries = max(0, min(2, raw_retries)) if idempotent else 0
        raw_failures = item.get("failure_conditions", [])
        failures = (
            tuple(str(f) for f in raw_failures if isinstance(f, str))
            if isinstance(raw_failures, list) else ()
        )
        built.append(Subtask(
            subtask_id=subtask_id.strip(),
            description=str(item.get("description") or f"Run {tool_name.strip()}")[:300],
            tool_name=tool_name.strip(),
            arguments=arguments,
            depends_on=deps,
            condition=condition.strip() if isinstance(condition, str) else None,
            expected_outcome=str(item.get("expected_outcome", ""))[:300],
            verification_criteria=str(
                item.get("verification") or item.get("verification_criteria") or ""
            )[:300],
            failure_conditions=failures,
            idempotent=idempotent,
            max_retries=max_retries,
        ))
    ordered = _topological_sort(built)
    return tuple(ordered)


def parse_plan(
    raw: str,
    *,
    max_steps: int = 5,
    original_objective: str = "",
    provenance: str = "text",
) -> TaskPlan:
    if not isinstance(raw, str) or not raw.strip():
        raise PlanValidationError("The model returned an empty plan.")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PlanValidationError("The model did not return valid JSON.") from exc
    if not isinstance(payload, dict):
        raise PlanValidationError("The plan must be a JSON object.")

    kind = payload.get("type")
    if kind == "response":
        response = payload.get("response")
        if not isinstance(response, str) or not response.strip():
            raise PlanValidationError("A response plan needs non-empty response text.")
        default_rk = RequestKind.SIMPLE_QUESTION.value
        return TaskPlan(
            kind="response",
            response=response.strip(),
            request_kind=_validate_request_kind(payload.get("request_kind"), default_rk),
        )

    if kind == "question":
        question = payload.get("question") or payload.get("response")
        if not isinstance(question, str) or not question.strip():
            raise PlanValidationError("A question plan needs non-empty question text.")
        return TaskPlan(
            kind="question",
            response=question.strip(),
            request_kind=RequestKind.NEEDS_CLARIFICATION.value,
        )

    if kind != "tool_plan":
        raise PlanValidationError("Unknown plan type.")

    # v2 structured plan shape: {"type":"tool_plan","subtasks":[...]} or nested under "task"
    task_obj = payload.get("task") if isinstance(payload.get("task"), dict) else None
    raw_subtasks = (
        task_obj.get("subtasks") if task_obj is not None and "subtasks" in task_obj
        else payload.get("subtasks")
    )
    if raw_subtasks is not None:
        subtasks = _build_subtasks_from_v2(raw_subtasks, max_steps=max_steps)
        default_rk = (
            RequestKind.CONDITIONAL.value if any(s.condition for s in subtasks)
            else RequestKind.MULTI_STEP.value if len(subtasks) > 1
            else RequestKind.SINGLE_ACTION.value
        )
        req_kind = _validate_request_kind(
            (task_obj or payload).get("request_kind"), default_rk
        )
        normalized = str(
            (task_obj or payload).get("normalized_objective") or original_objective
        ).strip()[:500]
        task = StructuredTask(
            task_id=uuid4().hex,
            original_objective=original_objective.strip()[:1000],
            normalized_objective=normalized,
            request_kind=req_kind,
            subtasks=subtasks,
            provenance=provenance,
        )
        actions = tuple(PlannedAction(s.tool_name, s.arguments) for s in subtasks)
        return TaskPlan(kind="tool_plan", actions=actions, request_kind=req_kind, task=task)

    # Legacy v1 plan shape: {"type":"tool_plan","steps":[{"tool":...,"arguments":{}}]}
    steps = payload.get("steps")
    if not isinstance(steps, list) or not steps:
        raise PlanValidationError("A tool plan must contain at least one step.")
    if len(steps) > max_steps:
        raise PlanValidationError(f"The plan exceeds the {max_steps}-step limit.")

    actions: list[PlannedAction] = []
    subtasks_list: list[Subtask] = []
    previous_id: str | None = None
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise PlanValidationError(f"Step {index} must be an object.")
        tool_name = step.get("tool")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise PlanValidationError(f"Step {index} has an invalid tool name.")
        arguments = _validate_arguments_json(step.get("arguments", {}), f"Step {index}")
        name = tool_name.strip()
        actions.append(PlannedAction(name, arguments))
        sid = f"s{index}"
        deps = (previous_id,) if previous_id is not None else ()
        subtasks_list.append(Subtask(
            subtask_id=sid,
            description=f"Run {name}",
            tool_name=name,
            arguments=arguments,
            depends_on=deps,
        ))
        previous_id = sid

    req_kind = _validate_request_kind(
        payload.get("request_kind"),
        RequestKind.MULTI_STEP.value if len(subtasks_list) > 1 else RequestKind.SINGLE_ACTION.value,
    )
    task = StructuredTask(
        task_id=uuid4().hex,
        original_objective=original_objective.strip()[:1000],
        normalized_objective=original_objective.strip()[:500],
        request_kind=req_kind,
        subtasks=tuple(subtasks_list),
        provenance=provenance,
    )
    return TaskPlan(kind="tool_plan", actions=tuple(actions), request_kind=req_kind, task=task)
