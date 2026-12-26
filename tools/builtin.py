from datetime import datetime
from tools.registry import ToolDefinition
from tools.permissions import PermissionLevel


def get_time():
    """Return the current local system date and time."""

    now = datetime.now().astimezone()

    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%I:%M:%S %p"),
        "timezone": now.tzname()
    }


def register_builtin_tools(registry):
    """Register SHWAN's built-in tools."""

    registry.register(
        ToolDefinition(
            name="get_time",
            description="Get the current local date and time.",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            handler=get_time,
            permission_level=PermissionLevel.SAFE
        )
    )
