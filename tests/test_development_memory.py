import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from assistant.development import create_proposal, development_request, source_for_feedback
from memory.v2.importance import importance_score, prioritize_facts
from memory.v2.retrieval import retrieve


class DevelopmentMemoryTests(unittest.TestCase):
    def test_importance_prioritizes_durable_facts(self):
        facts = [
            {"type": "temporary", "attribute": "goal"},
            {"type": "personal", "attribute": "name"},
            {"type": "goal", "attribute": "goal"},
        ]
        self.assertEqual([importance_score(f) for f in prioritize_facts(facts)],
                         [100, 85, 20])

    def test_retrieval_still_requires_relevance(self):
        self.assertEqual(retrieve("unrelated astronomy", [
            {"content": "My name is Abhay", "attribute": "name",
             "value": "Abhay", "status": "current"}
        ]), [])

    def test_proposal_is_a_document_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "assistant/voice/handsfree.py"
            source.parent.mkdir(parents=True)
            source.write_text("original source")
            client = Mock()
            client.chat_text.return_value = "Suggested change and test plan."
            path = create_proposal("Improve voice pauses", client, source="voice", root=root)
            self.assertEqual(source.read_text(), "original source")
            self.assertEqual(path.suffix, ".md")
            self.assertIn("Suggested change", path.read_text())
            self.assertIn("original source", str(client.chat_text.call_args))

    def test_request_detection(self):
        self.assertIsNone(development_request("Hello"))
        feedback = development_request("Suggest an improvement to voice pauses")
        self.assertEqual(source_for_feedback(feedback), "voice")
        self.assertEqual(development_request("/develop memory recall"), "memory recall")


if __name__ == "__main__":
    unittest.main()
