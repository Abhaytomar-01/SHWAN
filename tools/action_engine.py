
from dataclasses import dataclass
from typing import Any

from tools.registry import ToolRegistry


# ==========================================
# ACTION RESULT
# ==========================================

@dataclass
class ActionResult:
    success: bool
    message: str
    data: Any = None


# ==========================================
# ACTION ENGINE
# ==========================================

class ActionEngine:

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(
        self,
        tool_name: str,
        arguments: dict,
        approved: bool = False
    ) -> ActionResult:

        # 1. Check tool registration
        tool = self.registry.get(tool_name)

        if tool is None:
            return ActionResult(
                success=False,
                message="Tool is not registered."
            )

        # 2. Validate arguments
        if not isinstance(arguments, dict):
            return ActionResult(
                success=False,
                message="Arguments must be a dictionary."
            )

        expected_parameters = tool.parameters

        if not isinstance(expected_parameters, dict):
            return ActionResult(
                success=False,
                message="Tool parameter definition is invalid."
            )

        required = expected_parameters.get("required", [])
        properties = expected_parameters.get("properties", {})

        if not isinstance(required, list) or not isinstance(properties, dict):
            return ActionResult(
                success=False,
                message="Tool parameter schema is invalid."
            )

        if any(not isinstance(name, str) for name in required):
            return ActionResult(
                success=False,
                message="Required parameter definition is invalid."
            )

        if any(not isinstance(name, str) for name in properties):
            return ActionResult(
                success=False,
                message="Property definition is invalid."
            )

        if any(name not in properties for name in required):
            return ActionResult(
                success=False,
                message="Required parameter is missing from schema."
            )

        if any(name not in properties for name in arguments):
            return ActionResult(
                success=False,
                message="Unexpected argument supplied."
            )

        for name in required:
            if name not in arguments:
                return ActionResult(
                    success=False,
                    message=f"Missing required argument: {name}"
                )

        # 3. Require explicit approval
        if approved is not True:
            return ActionResult(
                success=False,
                message="Action requires explicit approval."
            )

        # 4. Execute registered handler
        try:
            result = tool.handler(**arguments)

            return ActionResult(
                success=True,
                message="Action executed successfully.",
                data=result
            )

        except Exception:
            return ActionResult(
                success=False,
                message="Tool execution failed."
            )
