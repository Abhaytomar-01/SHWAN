import unittest

from tools.registry import ToolDefinition, ToolRegistry
from tools.permissions import PermissionLevel


def sample_handler():
    return "21:00"


class TestToolRegistry(unittest.TestCase):

    def setUp(self):
        self.registry = ToolRegistry()

        self.time_tool = ToolDefinition(
            name="get_time",
            description="Returns the current time.",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            handler=sample_handler,
            permission_level=PermissionLevel.SAFE
        )

    def test_register_tool(self):
        self.registry.register(self.time_tool)
        self.assertTrue(self.registry.exists("get_time"))

    def test_retrieve_tool(self):
        self.registry.register(self.time_tool)
        tool = self.registry.get("get_time")

        self.assertIsNotNone(tool)
        self.assertEqual(tool.name, "get_time")

    def test_list_tools(self):
        self.registry.register(self.time_tool)

        tools = self.registry.list_tools()

        self.assertEqual(len(tools), 1)

    def test_duplicate_registration(self):
        self.registry.register(self.time_tool)

        with self.assertRaises(ValueError):
            self.registry.register(self.time_tool)

    def test_invalid_tool_definition(self):
        with self.assertRaises(TypeError):
            self.registry.register("not a tool")

    def test_empty_tool_name(self):
        invalid_tool = ToolDefinition(
            name="",
            description="Invalid tool",
            parameters={},
            handler=sample_handler,
            permission_level=PermissionLevel.SAFE
        )

        with self.assertRaises(ValueError):
            self.registry.register(invalid_tool)

    def test_invalid_handler(self):
        invalid_tool = ToolDefinition(
            name="invalid_tool",
            description="Invalid handler",
            parameters={},
            handler=None,
            permission_level=PermissionLevel.SAFE
        )

        with self.assertRaises(TypeError):
            self.registry.register(invalid_tool)

    def test_invalid_permission_level(self):
        invalid_tool = ToolDefinition(
            name="invalid_tool",
            description="Invalid permission",
            parameters={},
            handler=sample_handler,
            permission_level="safe"
        )

        with self.assertRaises(ValueError):
            self.registry.register(invalid_tool)

    def test_unregistered_tool(self):
        self.assertIsNone(self.registry.get("unknown_tool"))
        self.assertFalse(self.registry.exists("unknown_tool"))


if __name__ == "__main__":
    unittest.main()