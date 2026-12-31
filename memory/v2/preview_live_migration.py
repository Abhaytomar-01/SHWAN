
"""Read-only preview for the SHWAN Memory Engine v2 migration."""

import json

from memory import database
from memory.v2.migration import build_cleanup_plan


def load_records_read_only():
    connection = database.connect_db()

    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT id, category, content, memory_type, subject, status
            FROM memories
            ORDER BY id
        """)

        records = []

        for row in cursor.fetchall():
            memory_id, category, content, memory_type, subject, status = row

            records.append({
                "id": memory_id,
                "category": database.decrypt_value(category),
                "content": database.decrypt_value(content),
                "memory_type": database.decrypt_value(memory_type),
                "subject": database.decrypt_value(subject),
                "status": database.decrypt_value(status),
            })

        return records

    finally:
        connection.close()


def main():

    records = load_records_read_only()
    plan = build_cleanup_plan(records)

    print("\nSHWAN MEMORY MIGRATION PREVIEW")
    print("=" * 40)
    print(json.dumps(plan, indent=2, ensure_ascii=False))

    print("\nSafety verification:")
    print("Database writes: 0")
    print("Permanent deletions: 0")
    print("Approval required:", plan["requires_user_approval"])


if __name__ == "__main__":
    main()
