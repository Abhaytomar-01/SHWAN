"""Controlled memory consolidation and conflict detection.

Never silently overwrites, merges, or deletes records. Analysis produces
``ConsolidationProposal`` objects; execution requires an explicit,
single-use authorization grant and preserves history + typed links.
"""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from .control import is_current
from .normalization import lexical_score, normalize_text


SINGLE_VALUED_ATTRIBUTES = frozenset({"name"})


def _is_single_valued(attribute: str) -> bool:
    attr = normalize_text(attribute)
    return attr in SINGLE_VALUED_ATTRIBUTES or attr.startswith("favourite ")


@dataclass(frozen=True)
class ConsolidationProposal:
    """Unapplied consolidation candidate describing a relationship between memories."""

    kind: str  # "exact_duplicate" | "near_duplicate" | "contradiction" | "superseded" | "related"
    primary_id: int
    secondary_id: int
    reason: str
    similarity: float
    recommended_action: str  # "archive_duplicate" | "supersede_old" | "link_only" | "ask_user"
    metadata: dict[str, Any] = field(default_factory=dict)
    expected_primary_updated_at: str | None = None
    expected_secondary_updated_at: str | None = None
    expected_secondary_status: str | None = None

    def relation_type(self) -> str:
        return {
            "exact_duplicate": "duplicates",
            "near_duplicate": "duplicates",
            "contradiction": "contradicts",
            "superseded": "supersedes",
            "related": "supports",
        }.get(self.kind, "supports")

    def target_status(self) -> str | None:
        if self.recommended_action == "archive_duplicate":
            return "archived"
        if self.recommended_action == "supersede_old":
            return "past"
        return None

    def to_request_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "primary_id": int(self.primary_id),
            "secondary_id": int(self.secondary_id),
            "recommended_action": self.recommended_action,
            "relation_type": self.relation_type(),
            "target_status": self.target_status(),
            "expected_primary_updated_at": self.expected_primary_updated_at,
            "expected_secondary_updated_at": self.expected_secondary_updated_at,
            "expected_secondary_status": self.expected_secondary_status,
        }


def analyze_memories_for_consolidation(
    records: list[dict[str, Any]],
    *,
    near_duplicate_threshold: float = 0.85,
) -> list[ConsolidationProposal]:
    """Detect duplicates, near-duplicates, contradictions, and related memories."""
    active = [
        r for r in records
        if is_current(r) and r.get("status") not in ("soft_deleted", "archived", "past", "superseded")
    ]
    proposals: list[ConsolidationProposal] = []
    seen_pairs: set[tuple[str, int, int]] = set()

    def _add(kind: str, first: dict, second: dict, reason: str, score: float, action: str, meta=None):
        a, b = int(first["id"]), int(second["id"])
        key = (kind, min(a, b), max(a, b))
        if key in seen_pairs or a == b:
            return
        seen_pairs.add(key)
        proposals.append(
            ConsolidationProposal(
                kind=kind,
                primary_id=a,
                secondary_id=b,
                reason=reason,
                similarity=round(float(score), 4),
                recommended_action=action,
                metadata=dict(meta or {}),
                expected_primary_updated_at=first.get("updated_at") or first.get("created_at"),
                expected_secondary_updated_at=second.get("updated_at") or second.get("created_at"),
                expected_secondary_status=second.get("status"),
            )
        )

    for i in range(len(active)):
        r1 = active[i]
        c1 = normalize_text(r1.get("content") or "")
        a1 = normalize_text(r1.get("attribute") or "")
        v1 = normalize_text(r1.get("value") or "")
        p1 = r1.get("project_id")
        for j in range(i + 1, len(active)):
            r2 = active[j]
            c2 = normalize_text(r2.get("content") or "")
            a2 = normalize_text(r2.get("attribute") or "")
            v2 = normalize_text(r2.get("value") or "")
            p2 = r2.get("project_id")

            # Do not merge facts belonging to different explicit projects.
            if p1 and p2 and p1 != p2:
                continue

            if c1 and c1 == c2:
                _add(
                    "exact_duplicate", r1, r2,
                    "Normalized content matches exactly.", 1.0, "archive_duplicate",
                )
                continue

            # Contradictory single-valued attribute or same project+attribute with different values.
            same_scope = (p1 == p2)
            if a1 and a1 == a2 and v1 and v2 and v1 != v2 and same_scope:
                if _is_single_valued(a1):
                    # Newer record is proposed as superseding candidate, requiring user choice.
                    _add(
                        "contradiction", r2, r1,
                        f"Conflicting values for single-valued attribute '{a1}'.",
                        0.0, "ask_user",
                        {"attribute": a1, "older_id": r1["id"], "newer_id": r2["id"]},
                    )
                    continue

            if c1 and c2:
                seq = SequenceMatcher(None, c1, c2).ratio()
                lex = lexical_score(c1, c2)
                sim = max(seq, lex)
                if sim >= near_duplicate_threshold:
                    _add(
                        "near_duplicate", r1, r2,
                        "High content similarity; review before merging.",
                        sim, "ask_user",
                    )
                elif a1 and a1 == a2 and v1 and v2 and v1 != v2 and same_scope:
                    _add(
                        "related", r1, r2,
                        f"Both records describe attribute '{a1}'.",
                        sim, "link_only",
                        {"attribute": a1},
                    )
    return proposals


def apply_consolidation_proposal(
    proposal: ConsolidationProposal,
    *,
    authorization=None,
) -> dict[str, Any]:
    """Execute one user-approved consolidation proposal in a single DB transaction.

    Status transition, history snapshot, typed relationship link, and
    idempotency receipt commit atomically or roll back completely.
    """
    from memory import service as memory_service

    if authorization is None:
        raise PermissionError("Explicit single-use authorization is required for consolidation.")
    return memory_service.apply_consolidation(proposal, authorization=authorization)
