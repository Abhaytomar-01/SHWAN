"""Isolated field-encryption check; never opens SHWAN's live database."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from memory import database
from memory.service import save_memory


class MemoryEncryptionTests(unittest.TestCase):
    def test_values_are_encrypted_at_rest(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(database, "DATABASE_PATH", Path(folder) / "test.db"), \
             patch.object(database, "_cipher", Fernet(Fernet.generate_key())):
            connection = database._connect_db()
            try:
                database.create_tables(connection)
            finally:
                connection.close()

            save_memory("security_test", "synthetic encryption fixture",
                        approved=True, authorization_source="isolated_test")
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
