"""Read-only audit of SHWAN's existing memory database."""

import re
from collections import defaultdict

from memory.database import (
    get_structured_memories,
    is_valid_embedding,
)


def normalize(text):
    return " ".join((text or "").lower().split()).strip()


def audit_memories():
    memories = get_structured_memories()

    print("\n========== SHWAN MEMORY AUDIT ==========")
    print(f"Total memories: {len(memories)}")

    if not memories:
        print("No memories found.")
        return

    exact_duplicates = defaultdict(list)
    missing_metadata = []
    invalid_embeddings = []
    suspicious_records = []

    for memory in memories:
        memory_id = memory["id"]
        content = memory["content"] or ""

        exact_duplicates[normalize(content)].append(memory_id)

        if not all((
            memory["memory_type"],
            memory["subject"],
            memory["status"],
        )):
            missing_metadata.append(memory_id)

        if not is_valid_embedding(memory["embedding"]):
            invalid_embeddings.append(memory_id)

        # Flag possible accidentally combined statements.
        if re.search(r"[.!?][A-Z]", content):
            suspicious_records.append(memory_id)

        if len(content.strip()) < 3:
            suspicious_records.append(memory_id)

    duplicates = {
        content: ids
        for content, ids in exact_duplicates.items()
        if content and len(ids) > 1
    }

    print(f"\nExact duplicate groups: {len(duplicates)}")
    for ids in duplicates.values():
        print(f"  IDs: {ids}")

    print(f"\nMissing metadata: {len(missing_metadata)}")
    print(f"  IDs: {missing_metadata}")

    print(f"\nInvalid/missing embeddings: {len(invalid_embeddings)}")
    print(f"  IDs: {invalid_embeddings}")

    suspicious_records = sorted(set(suspicious_records))
    print(f"\nPotentially malformed records: {len(suspicious_records)}")
    print(f"  IDs: {suspicious_records}")

    print("\n========== MEMORY CONTENT REVIEW ==========")

    for memory in memories:
        print(
            f"\nID: {memory['id']}"
            f"\nType: {memory['memory_type']}"
            f"\nSubject: {memory['subject']}"
            f"\nStatus: {memory['status']}"
            f"\nContent: {memory['content']}"
        )

    print("\n========== AUDIT COMPLETE ==========")
    print("No database changes were made.")


if __name__ == "__main__":
    audit_memories()