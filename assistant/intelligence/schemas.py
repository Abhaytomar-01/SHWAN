"""Strict parsing and validation for model-proposed plans.

The model is an untrusted planner. Its output is data, never executable code.
"""

from dataclasses import dataclass, field
import json
from typing import Any


@dataclass(frozen=True)
class PlannedAction:
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskPlan:
    kind: str
    response: str = ""
    actions: tuple[PlannedAction, ...] = ()


class PlanValidationError(ValueError):
    pass


def parse_plan(raw: str, *, max_steps: int = 5) -> TaskPlan:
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
        return TaskPlan(kind="response", response=response.strip())

    if kind == "question":
        question = payload.get("question") or payload.get("response")
        if not isinstance(question, str) or not question.strip():
            raise PlanValidationError("A question plan needs non-empty question text.")
        return TaskPlan(kind="question", response=question.strip())

    if kind != "tool_plan":
        raise PlanValidationError("Unknown plan type.")

    steps = payload.get("steps")
    if not isinstance(steps, list) or not steps:
        raise PlanValidationError("A tool plan must contain at least one step.")
    if len(steps) > max_steps:
        raise PlanValidationError(f"The plan exceeds the {max_steps}-step limit.")

    actions = []
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise PlanValidationError(f"Step {index} must be an object.")
        tool_name = step.get("tool")
        arguments = step.get("arguments", {})
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise PlanValidationError(f"Step {index} has an invalid tool name.")
        if not isinstance(arguments, dict):
            raise PlanValidationError(f"Step {index} arguments must be an object.")
        # Ensure values are JSON-safe and finite before hashing or dispatch.
        try:
            json.dumps(arguments, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise PlanValidationError(f"Step {index} arguments are not JSON-safe.") from exc
        actions.append(PlannedAction(tool_name.strip(), arguments))
    return TaskPlan(kind="tool_plan", actions=tuple(actions))
