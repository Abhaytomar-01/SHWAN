"""Bounded, permission-aware orchestration for SHWAN."""

from dataclasses import dataclass, field
from typing import Any

from tools.permissions import PermissionStatus
from .context import ConversationContext
from .planner import TaskPlanner
from .response import ResponseGenerator
from .tool_selector import ToolSelector


@dataclass
class IntelligenceResult:
    success: bool
    message: str
    kind: str
    plan: Any = None
    execution_records: list[dict] = field(default_factory=list)


class IntelligenceEngine:
    def __init__(self, client, registry, action_engine, permission_manager,
                 max_steps=5, max_messages=12):
        self.client = client
        self.registry = registry
        self.action_engine = action_engine
        self.permission_manager = permission_manager
        self.selector = ToolSelector(registry)
        self.context = ConversationContext(max_messages=max_messages)
        self.planner = TaskPlanner(client, self.selector, max_steps=max_steps)
        self.responses = ResponseGenerator(client)
        self.max_steps = max_steps

    def process(self, user_input, conversation=None, memories=None):
        if not isinstance(user_input, str) or not user_input.strip():
            return IntelligenceResult(False, "Please provide a request.", "invalid_input")
        history = self.context.sanitize(conversation or [])
        if not history or history[-1].get("role") != "user" or history[-1].get("content") != user_input:
            history.append({"role": "user", "content": user_input[-4000:]})
        try:
            plan = self.planner.plan(history, memories)
        except Exception as exc:
            return IntelligenceResult(False, f"I couldn't create a reliable task plan: {exc}", "planning_error")

        if plan.kind == "response":
            return IntelligenceResult(True, plan.response, "response", plan=plan)

        records = []
        for index, action in enumerate(plan.actions, start=1):
            tool = self.selector.find(action.tool_name)
            if tool is None:
                records.append({"step": index, "tool": action.tool_name, "status": "rejected", "reason": "Tool is not registered."})
                break

            # Core-owned permission decision. The model cannot issue grants.
            decision = self.permission_manager.evaluate(tool.permission_level)
            grant = None
            if decision.status != PermissionStatus.ALLOWED:
                grant = self.action_engine.request_approval(action.tool_name, action.arguments)
                if grant is None:
                    records.append({"step": index, "tool": action.tool_name, "status": "not_approved", "reason": "User did not approve this action."})
                    break

            result = self.action_engine.execute(action.tool_name, action.arguments, approval_grant=grant)
            record = {"step": index, "tool": action.tool_name, "status": "success" if result.success else "failed", "message": result.message}
            if result.success:
                record["data"] = result.data
            records.append(record)
            if not result.success:
                break

        try:
            message = self.responses.from_execution(user_input, records)
        except Exception:
            # Fallback uses only the verified local execution records.
            summaries = [f"{r['tool']}: {r['status']}" for r in records]
            message = "Execution summary: " + "; ".join(summaries)
        all_success = bool(records) and all(r["status"] == "success" for r in records)
        return IntelligenceResult(all_success, message, "tool_plan", plan, records)
