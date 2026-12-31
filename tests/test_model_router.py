import os
import unittest
from unittest.mock import patch

from assistant import model_router as router


class ModelRouterTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"SHWAN_ROUTING": "on"}, clear=True)
        self.env.start()
        self.override = patch.object(router, "_override", None)
        self.override.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.override.stop)

    def test_routes_and_escalation(self):
        self.assertEqual(router.choose_role("Hello"), "fast")
        self.assertEqual(router.choose_role("Debug this Python code"), "heavy")
        with router.model_turn("Hello"):
            self.assertEqual(router.current_chat_model("default"), "llama3.2:3b")
            self.assertTrue(router.escalate_to_heavy())
            self.assertEqual(router.current_chat_model("default"), "gemma4:12b")
        self.assertEqual(router.current_chat_model("default"), "default")

    def test_optional_code_model_and_override(self):
        os.environ["SHWAN_CODE_MODEL"] = "example-code:latest"
        self.assertEqual(router.choose_role("Write Python code"), "code")
        router.model_command("/model use heavy")
        with router.model_turn("Hello"):
            self.assertEqual(router.current_chat_model("default"), "gemma4:12b")
        router.model_command("/model use auto")

    def test_gemma_and_qwen_manual_selection(self):
        router.model_command("/model use gemma")
        with router.model_turn("Hello"):
            self.assertEqual(router.current_chat_model("default"), "gemma4:12b")
        router.model_command("/model use qwen")
        with router.model_turn("Hello"):
            self.assertEqual(router.current_chat_model("default"), "qwen3:8b")
        router.model_command("/model use auto")

    def test_heavy_override_is_respected(self):
        os.environ["SHWAN_HEAVY_MODEL"] = "custom:latest"
        self.assertEqual(router.model_roles()["heavy"], "custom:latest")

    def test_unload_happens_before_request(self):
        events = []
        with patch.object(router, "_running", return_value=["qwen3:8b", "other:latest"]), \
             patch.object(router, "_unload", side_effect=lambda url, name: events.append(("unload", name))):
            result = router.managed_request("http://localhost", "llama3.2:3b",
                                            lambda: events.append(("send", "fast")) or "ok")
        self.assertEqual(result, "ok")
        self.assertEqual(events, [("unload", "qwen3:8b"), ("send", "fast")])

    def test_failed_unload_never_starts_next_model(self):
        with patch.object(router, "_running", return_value=["qwen3:8b"]), \
             patch.object(router, "_unload", side_effect=RuntimeError("still loaded")):
            with self.assertRaises(RuntimeError):
                router.managed_request("http://localhost", "llama3.2:3b",
                                       lambda: self.fail("request should not run"))


if __name__ == "__main__":
    unittest.main()
