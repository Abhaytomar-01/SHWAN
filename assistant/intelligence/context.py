"""Bounded conversation context and session-only task reference state."""

from copy import deepcopy
from typing import Any


class SessionTaskContext:
    """In-memory conversational references for follow-up turns.

    Kept separate from personal long-term memory so ordinary conversation
    transcripts and transient tool results are never auto-saved.
    """

    def __init__(self, max_artifacts: int = 8):
        self.max_artifacts = max(1, int(max_artifacts))
        self.active_task_id: str | None = None
        self.last_objective: str = ""
        self.pending_clarification: str | None = None
        self.recent_artifacts: list[dict[str, Any]] = []

    def record_task(self, task_id: str, objective: str, artifacts: dict[str, Any] | None = None) -> None:
        self.active_task_id = task_id
        self.last_objective = objective[:500]
        if artifacts:
            for key, value in artifacts.items():
                summary = {
                    "ref": f"{task_id}:{key}",
                    "subtask_id": key,
                    "data": deepcopy(value),
                }
                self.recent_artifacts.append(summary)
            self.recent_artifacts = self.recent_artifacts[-self.max_artifacts:]

    def prompt_summary(self) -> dict[str, Any] | None:
        if not self.active_task_id and not self.recent_artifacts:
            return None
        return {
            "active_task_id": self.active_task_id,
            "last_objective": self.last_objective,
            "recent_artifacts": deepcopy(self.recent_artifacts[-4:]),
        }

    def clear(self) -> None:
        self.active_task_id = None
        self.last_objective = ""
        self.pending_clarification = None
        self.recent_artifacts.clear()


class ConversationContext:
    def __init__(self, max_messages: int = 12, max_chars_per_message: int = 4000):
        if type(max_messages) is not int or max_messages < 2:
            raise ValueError("max_messages must be an integer >= 2")
        if type(max_chars_per_message) is not int or max_chars_per_message < 100:
            raise ValueError("max_chars_per_message must be an integer >= 100")
        self.max_messages = max_messages
        self.max_chars_per_message = max_chars_per_message

    def sanitize(self, messages):
        if not isinstance(messages, list):
            return []
        result = []
        for item in messages[-self.max_messages:]:
            if not isinstance(item, dict):
                continue
            role, content = item.get("role"), item.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                continue
            result.append({"role": role, "content": content[-self.max_chars_per_message:]})
        return deepcopy(result)
