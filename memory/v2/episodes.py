"""Grounded episodic memory proposal validation.

This module never accesses the database and never trusts raw LLM output.
Episodes must be compact, meaningful, and grounded in actual user statements
or verified execution outcomes — never full conversation transcripts or
wake-word audio.
"""

from dataclasses import dataclass, field
import re
from typing import Any

from .normalization import normalize_text
from .schema_v3 import (
    EPISODE_EVENT_TYPES,
    validate_confidence,
    validate_sensitivity,
)


MAX_EPISODE_SUMMARY_CHARS = 320
MAX_EPISODE_SUMMARY_WORDS = 55

# Reject transcript-like multi-turn dumps.
_TRANSCRIPT_PATTERN = re.compile(r"(?:^|\n)\s*(?:user|assistant|shwan|system)\s*:", re.IGNORECASE)
_SUCCESS_CLAIM = re.compile(
    r"\b(?:completed|succeeded|finished|done|successfully|saved|created|sent|verified)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EpisodeProposal:
    """Unpersisted episodic memory candidate requiring explicit user approval."""

    summary: str
    event_type: str
    source: str = "user_approved"
    confidence: float = 0.7
    sensitivity: str = "normal"
    project_id: str | None = None
    task_run_id: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    dedup_key_basis: str = ""

    def to_request_dict(self) -> dict[str, Any]:
        summary = " ".join((self.summary or "").split()).strip()
        event_type = (self.event_type or "").strip().casefold()
        basis = self.dedup_key_basis or f"{event_type}|{self.project_id or ''}|{self.task_run_id or ''}|{summary}"
        return {
            "summary": summary,
            "event_type": event_type,
            "source": (self.source or "user_approved").strip(),
            "confidence": self.confidence,
            "sensitivity": (self.sensitivity or "normal").strip().casefold(),
            "project_id": self.project_id,
            "task_run_id": self.task_run_id,
            "provenance": dict(self.provenance or {}),
            "dedup_key_basis": basis,
        }


def validate_episode_proposal(
    proposal: EpisodeProposal,
    *,
    source_text: str | None = None,
    actual_task_outcome: str | None = None,
) -> EpisodeProposal:
    """Validate an episode proposal strictly before approval/persistence.

    Raises ``ValueError`` for empty, oversized, transcript-like, invalid, or
    fabricated proposals.
    """
    summary = " ".join((proposal.summary or "").split()).strip()
    if not summary:
        raise ValueError("Episode summary cannot be empty.")
    if len(summary) > MAX_EPISODE_SUMMARY_CHARS or len(summary.split()) > MAX_EPISODE_SUMMARY_WORDS:
        raise ValueError("Episode summary is too long; raw transcripts are not allowed.")
    if _TRANSCRIPT_PATTERN.search(proposal.summary or ""):
        raise ValueError("Episode summary must not contain raw conversation transcripts.")

    event_type = (proposal.event_type or "").strip().casefold()
    if event_type not in EPISODE_EVENT_TYPES:
        raise ValueError(f"Unsupported episode event_type: {proposal.event_type!r}")

    confidence = validate_confidence(proposal.confidence)
    if confidence is None:
        confidence = 0.6
    # Never allow fabricated 1.0 confidence for LLM-inferred proposals.
    if proposal.source in ("llm_proposal", "inferred") and confidence >= 1.0:
        raise ValueError("LLM-inferred episode proposals cannot claim confidence=1.0.")

    sensitivity = validate_sensitivity(proposal.sensitivity)

    # Ground LLM/user proposals in the actual source text when supplied.
    if source_text is not None:
        norm_src = normalize_text(source_text)
        norm_sum = normalize_text(summary)
        src_words = {w for w in norm_src.split() if len(w) > 2}
        sum_words = {w for w in norm_sum.split() if len(w) > 2}
        if not norm_src or not sum_words:
            raise ValueError("Episode proposal could not be grounded in source text.")
        overlap = len(src_words & sum_words) / len(sum_words)
        if overlap < 0.45:
            raise ValueError("Episode proposal is not sufficiently grounded in the source text.")

    # Never allow failed, unknown, or interrupted tasks to be recorded as successes.
    if actual_task_outcome is not None:
        outcome_norm = actual_task_outcome.strip().casefold()
        if outcome_norm in ("failed", "unknown", "interrupted", "requires_user_input", "cancelled", "partial"):
            if outcome_norm != "partial" and _SUCCESS_CLAIM.search(summary):
                raise ValueError(
                    f"Cannot record a task with outcome '{outcome_norm}' as completed/successful."
                )
            if outcome_norm == "partial" and re.search(r"\b(?:fully completed|all steps succeeded)\b", summary, re.I):
                raise ValueError("Cannot record a partial task as fully completed.")

    basis = proposal.dedup_key_basis or f"{event_type}|{proposal.project_id or ''}|{proposal.task_run_id or ''}|{summary}"
    return EpisodeProposal(
        summary=summary,
        event_type=event_type,
        source=(proposal.source or "user_approved").strip(),
        confidence=confidence,
        sensitivity=sensitivity,
        project_id=proposal.project_id,
        task_run_id=proposal.task_run_id,
        provenance=dict(proposal.provenance or {}),
        dedup_key_basis=basis,
    )


_VALID_TASK_OUTCOMES = frozenset({
    "success",
    "failed",
    "partial",
    "unknown",
    "requires_user_input",
    "interrupted",
    "cancelled",
    "pending",
})


def classify_episode_outcome(episode: dict[str, Any]) -> str:
    """Authoritative outcome classifier for persisted or proposed episodes.

    Never infers ``"success"`` from missing or malformed metadata.
    Milestones remain ``"milestone"`` rather than being conflated with
    completed tasks.
    """
    if not isinstance(episode, dict):
        return "unknown"
    status = str(episode.get("status") or "").strip().casefold()
    if status and status != "active":
        return "inactive"
    ev_type = str(episode.get("event_type") or "").strip().casefold()
    prov = episode.get("provenance")
    raw_outcome = prov.get("task_outcome") if isinstance(prov, dict) else None
    normalized = (
        raw_outcome.strip().casefold()
        if isinstance(raw_outcome, str) and raw_outcome.strip()
        else None
    )

    if ev_type == "milestone":
        return "milestone"
    if ev_type in ("task_outcome", "outcome"):
        if normalized in _VALID_TASK_OUTCOMES:
            return normalized
        return "unknown"
    if normalized in _VALID_TASK_OUTCOMES:
        return normalized
    return ev_type or "unknown"
