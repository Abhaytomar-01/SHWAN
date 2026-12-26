"""Bounded conversation context for the intelligence engine."""

from copy import deepcopy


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
