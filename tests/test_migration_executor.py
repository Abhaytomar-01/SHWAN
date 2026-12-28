import sqlite3
import tempfile
import unittest
from pathlib import Path

from memory.v2.migration_executor import (
    apply_migration,
    restore_archived_memory,
)
from memory.authorization import authorize_memory_write


def encrypt(value):
    return None if value is None else "ENC:" + str(value)


def decrypt(value):
    return None if value is None else value.removeprefix("ENC:")


class MigrationExecutorTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "test.db"
        self.connection = sqlite3.connect(self.db_path)

        self.connection.executescript("""
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                embedding TEXT,
                memory_type TEXT,
                subject TEXT,
                status TEXT
            );

            CREATE TABLE memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                old_category TEXT NOT NULL,
                old_content TEXT NOT NULL,
                old_embedding TEXT,
                new_category TEXT NOT NULL,
                new_content TEXT NOT NULL,
                new_embedding TEXT,
                changed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                old_memory_type TEXT,
                old_subject TEXT,
                old_status TEXT,
                new_memory_type TEXT,
                new_subject TEXT,
                new_status TEXT
            );
        """)

        self.seed_database()

    def tearDown(self):
        self.connection.close()
        self.temp.cleanup()

    def seed_database(self):
        records = [
            (1, "personal", "The user's name is Abhay.", "general",
             "The user's name is Abhay", "unknown"),
            (2, "personal", "My favourite programming language is C++.",
             "preference", "C++", "current"),
            (3, "personal", "My favourite game is GTA V.",
             "preference", "GTA V", "current"),
            (4, "personal", "My favourite game is GTA V.",
             "preference", "GTA V", "current"),
            (5, "personal", "My favourite programming language is C++.",
             "preference", "C++", "current"),
            (6, "personal",
             "I use a MacBook Air M5.What's my favourite game?",
             "possession",
             "a MacBook Air M5.What's my favourite game", "current"),
            (7, "personal", "I own a MacBook Air M5 with 16GB RAM.",
             "possession", "a MacBook Air M5 with 16GB RAM", "current"),
            (8, "security_test", "SHWAN encryption is working",
             "general", "SHWAN encryption is working", "unknown"),
            (9, "security_test", "SHWAN encryption is working",
             "general", "SHWAN encryption is working", "unknown"),
            (10, "security_test", "SHWAN encryption is working",
             "general", "SHWAN encryption is working", "unknown"),
            (11, "security_test", "SHWAN encryption is working",
             "general", "SHWAN encryption is working", "unknown"),
            (12, "general",
             "I am learning C++ and building a local AI assistant called SHWAN.",
             "learning", "C++ and building a local AI assistant called SHWAN",
             "active"),
            (13, "general", "I enjoy playing GTA V",
             "preference", "playing GTA V", "current"),
            (14, "general", "I like playing GTA V",
             "preference", "playing GTA V", "current"),
            (15, "general", "I enjoy playing GTA V",
             "preference", "playing GTA V", "current"),
            (16, "general", "I am learning C++",
             "learning", "C++", "active"),
            (17, "general", "I am learning Python",
             "learning", "Python", "active"),
            (18, "general", "I am learning Java",
             "learning", "Java", "active"),
            (19, "general", "My favourite programming language is Python",
             "preference", "Python", "current"),
        ]

        for memory_id, category, content, kind, subject, status in records:
            self.connection.execute("""
                INSERT INTO memories (
                    id, category, content, memory_type, subject, status
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                memory_id,
                encrypt(category),
                encrypt(content),
                encrypt(kind),
                encrypt(subject),
                encrypt(status),
            ))

        self.connection.commit()

    def apply_approved_migration(self):
        grant = authorize_memory_write(
            "apply_memory_migration", {"migration": "v2_cleanup"},
            approved=True, source="test_fixture",
        )
        return apply_migration(self.connection, encrypt, decrypt, authorization=grant)

    def restore_approved_archive(self, memory_id):
        grant = authorize_memory_write(
            "restore_archived_memory", {"memory_id": memory_id},
            approved=True, source="test_fixture",
        )
        return restore_archived_memory(self.connection, memory_id, authorization=grant)

    def test_migration_and_restore(self):
        result = self.apply_approved_migration()

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["archived"], 9)
        self.assertEqual(result["repaired"], 1)
        self.assertEqual(result["reclassified"], 1)
        self.assertEqual(result["permanent_deletions"], 0)

        active_ids = {
            row[0] for row in self.connection.execute(
                "SELECT id FROM memories"
            )
        }

        self.assertEqual(
            active_ids,
            {1, 2, 3, 6, 7, 12, 13, 16, 17, 18},
        )

        repaired = self.connection.execute("""
            SELECT content, memory_type, subject, status, embedding
            FROM memories WHERE id = 6
        """).fetchone()

        self.assertEqual(
            tuple(decrypt(v) if i < 4 else v
                  for i, v in enumerate(repaired)),
            ("I use a MacBook Air M5.", "possession",
             "MacBook Air M5", "current", None),
        )

        project = self.connection.execute("""
            SELECT category, content, memory_type, subject, status, embedding
            FROM memories WHERE id = 12
        """).fetchone()

        self.assertEqual(
            tuple(decrypt(v) if i < 5 else v
                  for i, v in enumerate(project)),
            ("project",
             "I am building a local AI assistant called SHWAN.",
             "project", "SHWAN", "active", None),
        )

        history = self.connection.execute("""
            SELECT old_content, new_content
            FROM memory_history
            WHERE memory_id = 12
        """).fetchone()

        self.assertEqual(decrypt(history[0]),
                         "I am learning C++ and building a local AI assistant called SHWAN.")
        self.assertEqual(decrypt(history[1]),
                         "I am building a local AI assistant called SHWAN.")

        # Restore one archived record and verify its original ciphertext.
        archived = self.connection.execute("""
            SELECT category, content
            FROM memory_archive WHERE original_memory_id = 4
        """).fetchone()

        self.assertTrue(self.restore_approved_archive(4))

        restored = self.connection.execute("""
            SELECT category, content
            FROM memories WHERE id = 4
        """).fetchone()

        self.assertEqual(restored, archived)

        remaining = self.connection.execute("""
            SELECT 1 FROM memory_archive WHERE original_memory_id = 4
        """).fetchone()

        self.assertIsNone(remaining)

    def test_manifest_mismatch_rolls_back_everything(self):
        self.connection.execute("""
            UPDATE memories SET content = ? WHERE id = 19
        """, (encrypt("Unexpected content"),))
        self.connection.commit()

        with self.assertRaises(RuntimeError):
            self.apply_approved_migration()

        self.assertEqual(
            self.connection.execute(
                "SELECT COUNT(*) FROM memories"
            ).fetchone()[0],
            19,
        )

        archive_table = self.connection.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'memory_archive'
        """).fetchone()

        self.assertIsNone(archive_table)

    def test_second_migration_attempt_is_rejected(self):
        self.apply_approved_migration()

        with self.assertRaises(RuntimeError):
            self.apply_approved_migration()

    def test_restore_rejects_existing_id(self):
        self.apply_approved_migration()

        archived = self.connection.execute("""
            SELECT category, content, created_at, embedding,
                   memory_type, subject, status
            FROM memory_archive
            WHERE original_memory_id = 4
        """).fetchone()

        self.connection.execute("""
            INSERT INTO memories (
                id, category, content, created_at, embedding,
                memory_type, subject, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (4, *archived))

        self.connection.commit()

        with self.assertRaises(RuntimeError):
            self.restore_approved_archive(4)

        remaining = self.connection.execute("""
            SELECT 1 FROM memory_archive
            WHERE original_memory_id = 4
        """).fetchone()

        self.assertIsNotNone(remaining)

    def test_missing_archive_cannot_be_restored(self):
        with self.assertRaises(ValueError):
            self.restore_approved_archive(999)


if __name__ == "__main__":
    unittest.main(verbosity=2)
