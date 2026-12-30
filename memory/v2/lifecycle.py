"""Natural-language lifecycle classification for Memory 2.0.

Pure intent-detection helpers that never touch the database and never
authorize destructive actions. Ambiguous or project-wide forget requests
always flag ``requires_explicit_confirmation=True`` so callers ask before
deleting anything.
"""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class MemoryLifecycleIntent:
    kind: str  # "recall_project" | "recall_decisions" | "recall_completed" | "correct" | "outdated" | "forget_item" | "forget_project" | "forget_ambiguous"
    target: str = ""
    requires_explicit_confirmation: bool = False
    is_broad_delete: bool = False


def classify_lifecycle_intent(message: str) -> MemoryLifecycleIntent | None:
    text = (message or "").strip().replace("’", "'")
    if not text:
        return None
    lowered = text.casefold()

    # Broad project-wide deletion — MUST require explicit strong confirmation.
    m = re.fullmatch(
        r"(?:please\s+)?forget\s+(?:everything|all(?:\s+memories|\s+facts)?)\s+"
        r"(?:about|related to|for|in)\s+(?:my\s+|the\s+)?(.+?)(?:\s+project)?[.!]*\s*",
        text,
        re.IGNORECASE,
    )
    if m:
        target = m.group(1).strip()
        if target.casefold() in ("this", "that", "it", "this project", "that project", "project"):
            return MemoryLifecycleIntent(
                "forget_ambiguous",
                target="",
                requires_explicit_confirmation=True,
                is_broad_delete=True,
            )
        return MemoryLifecycleIntent(
            "forget_project",
            target=target,
            requires_explicit_confirmation=True,
            is_broad_delete=True,
        )

    # Ambiguous bare forget ("forget it", "forget that", "forget everything").
    if re.fullmatch(
        r"(?:please\s+)?forget\s+(?:it|this|that|everything|all|my project|this project|that project)[.!]*\s*",
        text,
        re.IGNORECASE,
    ):
        return MemoryLifecycleIntent(
            "forget_ambiguous",
            target="",
            requires_explicit_confirmation=True,
            is_broad_delete=True,
        )

    # Explicit soft-delete / archive request (preserves history).
    m = re.fullmatch(
        r"(?:please\s+)?(?:soft[\s-]delete|archive)\s+"
        r"(?:the\s+memory\s+(?:about\s+)?|the\s+fact\s+(?:about\s+)?|that\s+|about\s+)?(.+?)[.!]*\s*",
        text,
        re.IGNORECASE,
    )
    if m:
        cleaned = re.sub(r"^(?:the\s+)?(?:memory|fact)\s+(?:about\s+)?", "", m.group(1).strip(), flags=re.IGNORECASE)
        return MemoryLifecycleIntent(
            "soft_delete",
            target=cleaned.strip(),
            requires_explicit_confirmation=True,
            is_broad_delete=False,
        )

    # Specific single-item forget.
    m = re.fullmatch(
        r"(?:please\s+)?forget\s+(?:that\s+|about\s+)?(?:the\s+fact\s+that\s+)?(.+?)[.!]*\s*",
        text,
        re.IGNORECASE,
    )
    if m:
        return MemoryLifecycleIntent(
            "forget_item",
            target=m.group(1).strip(),
            requires_explicit_confirmation=True,
            is_broad_delete=False,
        )

    # Outdated / correction markers.
    if re.search(
        r"\b(?:that(?:'s| is)?\s+outdated|this\s+is\s+outdated|no longer (?:true|accurate|current)|outdated info)\b",
        lowered,
    ):
        return MemoryLifecycleIntent("outdated", requires_explicit_confirmation=True)
    if re.search(
        r"\b(?:that\s+(?:information|fact)\s+is\s+(?:incorrect|wrong)|update\s+(?:that|this)\s+fact)\b",
        lowered,
    ) or re.match(r"^(?:actually|correction|please correct|update that)\b", lowered):
        return MemoryLifecycleIntent("correct", target=text, requires_explicit_confirmation=True)

    # Project / decision / completion recall.
    if re.search(r"\bwhat decisions? (?:did|have) (?:we|i) make\b", lowered):
        return MemoryLifecycleIntent("recall_decisions", target=text)
    if re.search(
        r"\bwhat (?:did|have) i (?:complete|completed|finish|finished|accomplish|accomplished)"
        r"(?:\s+(?:recently|today|lately|this week))?\b",
        lowered,
    ):
        return MemoryLifecycleIntent("recall_completed", target=text)
    m = re.search(r"\bwhat do you remember about (?:my\s+|the\s+)?(.+?)(?:\s+project)?[?.!\s]*$", text, re.IGNORECASE)
    if m:
        target = m.group(1).strip()
        if target.casefold() in ("me", "myself", "us"):
            return None
        return MemoryLifecycleIntent("recall_project", target=target)

    return None
