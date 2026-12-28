
from dataclasses import dataclass
from typing import Callable, Any

from tools.permissions import PermissionLevel
from tools.policy import ActionRisk


# ==========================================
# TOOL DEFINITION
# ==========================================

@dataclass(frozen=True)
class ToolDefinition:

    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]
    permission_level: PermissionLevel
    risk: ActionRisk | None = None


# ==========================================
# TOOL REGISTRY
# ==========================================

class ToolRegistry:

    def __init__(self):
        self._tools = {}

    def register(self, tool: ToolDefinition):

        if not isinstance(tool, ToolDefinition):
            raise TypeError("Expected a ToolDefinition.")

        if not tool.name or not isinstance(tool.name, str):
            raise ValueError("Tool name must be a non-empty string.")

        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered."
            )

        if not callable(tool.handler):
            raise TypeError("Tool handler must be callable.")

        if not isinstance(tool.permission_level, PermissionLevel):
            raise ValueError("Invalid tool permission level.")

        if tool.risk is not None and not isinstance(tool.risk, ActionRisk):
            raise ValueError("Invalid tool risk.")

        self._tools[tool.name] = tool

    def get(self, name: str):
        return self._tools.get(name)

    def list_tools(self):
        return list(self._tools.values())

    def exists(self, name: str):
        return name in self._tools
