
"""Read-only migration planner for Memory Engine v2."""

from .normalization import exact_duplicate


def build_cleanup_plan(records: list[dict]) -> dict:
    by_id = {int(row["id"]): row for row in records}
    actions = []

    def propose(memory_id, action, reason, **extra):
        if memory_id not in by_id:
            actions.append({
                "id": memory_id,
                "action": "review_required",
                "reason": "record_missing",
            })
            return

        actions.append({
            "id": memory_id,
            "action": action,
            "reason": reason,
            **extra,
        })

    # Archive duplicate C++ preference.
    if 2 in by_id and 5 in by_id:
        if exact_duplicate(by_id[2]["content"], by_id[5]["content"]):
            propose(
                5, "archive",
                "Duplicate of authoritative C++ preference",
                replacement_id=2,
            )

    # Incorrect favourite-language claim.
    propose(19, "archive", "Incorrect favourite-language claim")

    # Temporary encryption test records.
    for memory_id in (8, 9, 10, 11):
        if memory_id in by_id:
            content = by_id[memory_id]["content"].casefold()
            if "encryption is working" in content:
                propose(
                    memory_id, "archive",
                    "Temporary encryption test record",
                )

    # Duplicate GTA V preference.
    if 3 in by_id and 4 in by_id:
        if exact_duplicate(by_id[3]["content"], by_id[4]["content"]):
            propose(
                4, "archive",
                "Duplicate of memory 3",
                replacement_id=3,
            )

    if 13 in by_id and 15 in by_id:
        if exact_duplicate(by_id[13]["content"], by_id[15]["content"]):
            propose(
                15, "archive",
                "Duplicate of memory 13",
                replacement_id=13,
            )

    if 13 in by_id and 14 in by_id:
        propose(
            14, "archive",
            "Equivalent GTA V preference",
            replacement_id=13,
        )

    # Repair malformed possession memory.
    if 6 in by_id:
        propose(
            6,
            "repair",
            "Remove accidentally appended question",
            proposed_content="I use a MacBook Air M5.",
            proposed_category="personal",
            proposed_memory_type="possession",
            proposed_subject="MacBook Air M5",
            proposed_status="current",
        )

    # Option B: reclassify ID 12. Do not create a new record.
    if 12 in by_id:
        propose(
            12,
            "reclassify",
            "Retain the SHWAN project fact separately from C++ learning",
            proposed_content="I am building a local AI assistant called SHWAN.",
            proposed_category="project",
            proposed_memory_type="project",
            proposed_subject="SHWAN",
            proposed_status="active",
        )

    return {
        "mode": "dry_run",
        "records_examined": len(records),
        "proposed_actions": actions,
        "writes_performed": 0,
        "permanent_deletions": 0,
        "requires_user_approval": True,
    }
