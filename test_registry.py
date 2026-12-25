
from tools.registry import ToolDefinition, ToolRegistry


# Create registry
registry = ToolRegistry()


# Define a sample tool
def get_time():
    return "21:00"


time_tool = ToolDefinition(
    name="get_time",
    description="Returns the current time.",
    parameters={},
    handler=get_time
)


# Register tool
registry.register(time_tool)

print("Registered:", registry.exists("get_time"))

# Retrieve tool
tool = registry.get("get_time")
print("Tool name:", tool.name)
print("Tool description:", tool.description)

# List registered tools
print("Total tools:", len(registry.list_tools()))

# Test duplicate protection
try:
    registry.register(time_tool)
except ValueError as error:
    print("Duplicate protection:", error)

