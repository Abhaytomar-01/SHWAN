
from tools.registry import ToolDefinition, ToolRegistry
from tools.action_engine import ActionEngine


# Create registry and engine
registry = ToolRegistry()
engine = ActionEngine(registry)


# Sample tool
def add_numbers(a, b):
    return a + b


# Register tool
registry.register(
    ToolDefinition(
        name="add_numbers",
        description="Adds two numbers.",
        parameters={
            "required": ["a", "b"],
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"}
            }
        },
        handler=add_numbers
    )
)


# Test 1: Unauthorized execution
result = engine.execute(
    "add_numbers",
    {"a": 10, "b": 20}
)
print("Test 1 - Unauthorized:", result.success, result.message)


# Test 2: Missing argument
result = engine.execute(
    "add_numbers",
    {"a": 10},
    approved=True
)
print("Test 2 - Missing argument:", result.success, result.message)


# Test 3: Unknown tool
result = engine.execute(
    "delete_everything",
    {},
    approved=True
)
print("Test 3 - Unknown tool:", result.success, result.message)


# Test 4: Successful execution
result = engine.execute(
    "add_numbers",
    {"a": 10, "b": 20},
    approved=True
)
print("Test 4 - Successful:", result.success, result.data)
