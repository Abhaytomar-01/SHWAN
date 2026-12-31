import unittest

from assistant.intelligence.schemas import parse_plan, PlanValidationError
from assistant.intelligence.context import ConversationContext
from assistant.intelligence.engine import IntelligenceEngine
from assistant.core import SHWANCore
from tools.registry import ToolRegistry, ToolDefinition
from tools.permissions import PermissionLevel, PermissionManager
from tools.approval import ApprovalManager
from tools.action_engine import ActionEngine


class FakeClient:
    def __init__(self, plans=None):
        self.plans = list(plans or [])
        self.chat_calls = 0

    def chat_json(self, messages):
        self.chat_calls += 1
        return self.plans.pop(0)

    def chat_text(self, messages):
        return "The requested action completed."


class SchemaTests(unittest.TestCase):
    def test_response_plan(self):
        plan = parse_plan('{"type":"response","response":"Hello"}')
        self.assertEqual(plan.response, "Hello")

    def test_tool_plan(self):
        plan = parse_plan('{"type":"tool_plan","steps":[{"tool":"x","arguments":{}}]}')
        self.assertEqual(plan.actions[0].tool_name, "x")

    def test_reject_unknown_plan_type(self):
        with self.assertRaises(PlanValidationError):
            parse_plan('{"type":"python","code":"print(1)"}')

    def test_reject_too_many_steps(self):
        raw = '{"type":"tool_plan","steps":' + str([{"tool":"x","arguments":{}}] * 6).replace("'", '"') + '}'
        with self.assertRaises(PlanValidationError):
            parse_plan(raw, max_steps=5)

    def test_reject_non_object_arguments(self):
        with self.assertRaises(PlanValidationError):
            parse_plan('{"type":"tool_plan","steps":[{"tool":"x","arguments":[]}]}')

    def test_reject_non_finite_arguments(self):
        with self.assertRaises(PlanValidationError):
            parse_plan('{"type":"tool_plan","steps":[{"tool":"x","arguments":{"n":NaN}}]}')


class ContextTests(unittest.TestCase):
    def test_context_is_bounded_and_sanitized(self):
        context = ConversationContext(max_messages=2, max_chars_per_message=100)
        result = context.sanitize([
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u" * 200},
            {"role": "tool", "content": "ignored"},
        ])
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["content"]), 100)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        self.calls = []
        def echo(value):
            self.calls.append(value)
            return {"echo": value}
        self.registry.register(ToolDefinition(
            name="echo", description="Echo a value",
            parameters={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            handler=echo, permission_level=PermissionLevel.SAFE
        ))
        self.permissions = PermissionManager()
        self.approvals = ApprovalManager()
        self.actions = ActionEngine(self.registry, self.permissions, self.approvals)

    def test_response_does_not_execute_tools(self):
        client = FakeClient(['{"type":"response","response":"Hi"}'])
        engine = IntelligenceEngine(client, self.registry, self.actions, self.permissions)
        result = engine.process("Hi", [{"role":"user","content":"Hi"}])
        self.assertEqual(result.message, "Hi")
        self.assertEqual(self.calls, [])

    def test_safe_tool_plan_executes(self):
        client = FakeClient(['{"type":"tool_plan","steps":[{"tool":"echo","arguments":{"value":"hello"}}]}'])
        engine = IntelligenceEngine(client, self.registry, self.actions, self.permissions)
        result = engine.process("Echo hello", [{"role":"user","content":"Echo hello"}])
        self.assertEqual(self.calls, ["hello"])
        self.assertEqual(result.execution_records[0]["status"], "success")

    def test_unknown_tool_is_not_executed(self):
        client = FakeClient(['{"type":"tool_plan","steps":[{"tool":"delete_everything","arguments":{}}]}'])
        engine = IntelligenceEngine(client, self.registry, self.actions, self.permissions)
        result = engine.process("Do something", [{"role":"user","content":"Do something"}])
        self.assertEqual(self.calls, [])
        self.assertEqual(result.execution_records[0]["status"], "tool_not_found")

    def test_invalid_arguments_do_not_execute(self):
        client = FakeClient(['{"type":"tool_plan","steps":[{"tool":"echo","arguments":{"value":42}}]}'])
        engine = IntelligenceEngine(client, self.registry, self.actions, self.permissions)
        result = engine.process("Echo", [{"role":"user","content":"Echo"}])
        self.assertEqual(self.calls, [])
        self.assertEqual(result.execution_records[0]["status"], "invalid_args")

    def test_failed_step_stops_following_steps(self):
        client = FakeClient(['{"type":"tool_plan","steps":[{"tool":"echo","arguments":{"bad":"x"}},{"tool":"echo","arguments":{"value":"second"}}]}'])
        engine = IntelligenceEngine(client, self.registry, self.actions, self.permissions)
        result = engine.process("Run plan", [{"role":"user","content":"Run plan"}])
        self.assertFalse(result.success)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(self.calls, [])
        self.assertEqual(len(result.execution_records), 2)
        self.assertEqual(result.execution_records[0]["status"], "invalid_args")
        self.assertEqual(result.execution_records[1]["status"], "blocked")
        self.assertEqual(result.execution_records[1]["failure_kind"], "dependency")


class CoreIntegrationTests(unittest.TestCase):
    def test_core_owns_and_routes_intelligence_engine(self):
        client = FakeClient(['{"type":"response","response":"Integrated."}'])
        core = SHWANCore(ollama_client=client)
        result = core.process_message("Say hello", [{"role":"user","content":"Say hello"}])
        self.assertEqual(result.message, "Integrated.")
        self.assertTrue(core.registry.exists("get_time"))


if __name__ == "__main__":
    unittest.main()
