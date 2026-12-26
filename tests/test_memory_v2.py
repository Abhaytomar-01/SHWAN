import unittest
from memory.v2.extraction import extract_facts
from memory.v2.models import MemoryFact
from memory.v2.normalization import exact_duplicate
from memory.v2.retrieval import retrieve
from memory.v2.service import plan_fact_decision
from memory.v2.migration import build_cleanup_plan


class MemoryV2Tests(unittest.TestCase):
    def test_favourite_programming_language_extraction(self):
        fact = extract_facts("My favourite programming language is C++.")[0]
        self.assertEqual(fact.attribute, "favourite programming language")
        self.assertEqual(fact.value, "C++")

    def test_learning_python_is_not_favourite(self):
        fact = extract_facts("I am learning Python")[0]
        self.assertEqual(fact.memory_type, "learning")
        self.assertEqual(fact.status, "active")
        self.assertNotEqual(fact.attribute, "favourite programming language")

    def test_sentence_split_preserves_two_facts(self):
        facts = extract_facts("I am learning C++. I am building SHWAN.")
        self.assertEqual(len(facts), 2)

    def test_exact_duplicate_normalization(self):
        self.assertTrue(exact_duplicate("I like GTA V!", " i like gta v "))

    def test_attribute_aware_retrieval(self):
        records = [
            {"id": 1, "content": "My favourite game is GTA V.", "memory_type": "preference",
             "subject": "game", "attribute": "favourite game", "value": "GTA V", "status": "current"},
            {"id": 2, "content": "My favourite programming language is C++.",
             "memory_type": "preference", "subject": "programming language",
             "attribute": "favourite programming language", "value": "C++", "status": "current"},
        ]
        results = retrieve("What is my favourite programming language?", records)
        self.assertEqual(results[0].fact.source_memory_id, 2)

    def test_conflicting_attribute_requires_confirmation(self):
        incoming = {"content": "My favourite programming language is Python.",
                    "attribute": "favourite programming language",
                    "subject": "programming language", "value": "Python"}
        existing = [{"id": 2, "content": "My favourite programming language is C++.",
                     "attribute": "favourite programming language",
                     "subject": "programming language", "value": "C++"}]
        self.assertEqual(plan_fact_decision(incoming, existing)["decision"],
                         "request_user_confirmation")

    def test_migration_is_read_only(self):
        records = [
            {"id": 2, "content": "My favourite programming language is C++."},
            {"id": 5, "content": "My favourite programming language is C++."},
        ]
        plan = build_cleanup_plan(records)
        self.assertEqual(plan["writes_performed"], 0)
        self.assertEqual(plan["proposed_actions"][0]["action"], "archive")


if __name__ == "__main__":
    unittest.main()
