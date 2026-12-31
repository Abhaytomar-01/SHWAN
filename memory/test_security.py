"""Isolated field-encryption check; never opens SHWAN's live database."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from memory import database
from memory.service import initialize_memory_store, save_memory, authorize_user_write


class MemoryEncryptionTests(unittest.TestCase):
    def test_values_are_encrypted_at_rest(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(database, "DATABASE_PATH", Path(folder) / "test.db"), \
             patch.object(database, "_cipher", Fernet(Fernet.generate_key())):
            initialize_memory_store()
            request = dict(category="security_test", content="synthetic encryption fixture",
                           embedding=None, memory_type=None, subject=None, status=None,
                           attribute=None, value=None, source=None)
            with patch("builtins.input", return_value="yes"):
                grant = authorize_user_write(
                    "save_memory", request, "Approve isolated security test operation?",
                    source="isolated_test",
                )
            save_memory("security_test", "synthetic encryption fixture", authorization=grant)
            self.assertTrue(any(
                row[2] == "synthetic encryption fixture"
                for row in database.get_memories()
            ))
            connection = sqlite3.connect(database.DATABASE_PATH)
            try:
                rows = connection.execute(
                    "SELECT category, content FROM memories"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(len(rows), 1)
            self.assertNotIn(b"synthetic encryption fixture",
                             Path(database.DATABASE_PATH).read_bytes())
            self.assertFalse(any("security_test" in str(value) for row in rows for value in row))


if __name__ == "__main__":
    unittest.main()
