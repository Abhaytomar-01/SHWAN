"""Safe bridge between Intelligence 2.0 TaskStore and Memory 2.0 episodes.

Architectural separation:
- ``task-state.db`` remains the sole owner of execution graphs, retries,
  subtask status, and runtime recovery state.
- ``memory.db`` stores only compact, user-approved episodic summaries linked
  by ``task_run_id`` (and optional ``project_id``).

Safety rules:
- Never auto-persist raw tool calls, transcripts, or unapproved episodes.
- Failed, UNKNOWN, interrupted, cancelled, or partial tasks can NEVER be
  proposed or saved as completed/successful outcomes.
- Resuming or re-evaluating a task uses a deterministic ``dedup_key_basis``
  so duplicate episodes are never created.
"""

from typing import Any

from .episodes import EpisodeProposal, validate_episode_proposal


def _outcome_value(outcome: Any) -> str:
    return str(getattr(outcome, "value", outcome) or "").strip().casefold()


def propose_episode_from_task(
    task,
    outcome,
    *,
    project_id: str | None = None,
    sensitivity: str = "normal",
) -> EpisodeProposal | None:
    """Create an unpersisted episode proposal from a finished/meaningful task.

    Returns ``None`` for tasks that are still pending/running, or whose
    outcome is unknown/interrupted/requires_user_input/cancelled (avoiding
    premature or misleading episodic persistence).
    """
    outcome_str = _outcome_value(outcome)
    task_status = str(getattr(task, "status", "") or "").strip().casefold()
    if task_status in ("pending", "running", "interrupted", "unknown", "requires_input", "cancelled"):
        return None
    if outcome_str not in ("success", "failed", "partial"):
        return None

    # Only turn real tasks/workflows (not trivial greetings) into episode proposals.
    subtasks = getattr(task, "subtasks", ()) or ()
    if not subtasks:
        return None

    objective = " ".join(str(getattr(task, "normalized_objective", "") or getattr(task, "original_objective", "")).split())
    if not objective:
        return None
    if len(objective) > 180:
        objective = objective[:177].rstrip() + "..."

    completed = sum(1 for s in subtasks if getattr(s, "status", "") == "completed")
    failed = sum(1 for s in subtasks if getattr(s, "status", "") in ("failed", "blocked"))
    unknown = sum(1 for s in subtasks if getattr(s, "status", "") == "unknown")

    if outcome_str == "success":
        summary = f"Completed task: {objective} ({completed} step(s))."
        confidence = 0.85
    elif outcome_str == "partial":
        summary = f"Partially completed task: {objective} ({completed} ok, {failed} failed, {unknown} unknown)."
        confidence = 0.75
    else:
        summary = f"Task failed: {objective} ({failed} step(s) failed)."
        confidence = 0.8

    task_id = str(getattr(task, "task_id", "") or "").strip()
    if not task_id:
        return None

    completed_actions = [
        str(getattr(s, "tool_name", ""))
        for s in subtasks
        if getattr(s, "status", "") == "completed" and getattr(s, "tool_name", "")
    ]
    dependencies = {
        str(getattr(s, "subtask_id", "")): list(getattr(s, "depends_on", ()) or ())
        for s in subtasks
        if getattr(s, "depends_on", ())
    }
    proposal = EpisodeProposal(
        summary=summary,
        event_type="task_outcome",
        source="task_execution",
        confidence=confidence,
        sensitivity=sensitivity,
        project_id=project_id,
        task_run_id=task_id,
        provenance={
            "task_run_id": task_id,
            "original_request": str(getattr(task, "original_objective", "") or "")[:300],
            "task_outcome": outcome_str,
            "source_channel": str(getattr(task, "provenance", "text")),
            "completed_actions": completed_actions,
            "dependencies": dependencies,
            "replan_count": int(getattr(task, "replan_count", 0) or 0),
            "step_counts": {"completed": completed, "failed": failed, "unknown": unknown},
        },
        dedup_key_basis=f"task_outcome|{task_id}|{outcome_str}",
    )
    return validate_episode_proposal(proposal, actual_task_outcome=outcome_str)


def record_approved_task_episode(
    proposal: EpisodeProposal,
    *,
    episode_authorization,
    task_link_authorization=None,
    project_link_authorization=None,
) -> dict[str, Any]:
    """Persist an approved task episode and optional typed links via MemoryService.

    Each write requires its own single-use authorization grant.
    """
    from memory import service as memory_service

    validated = validate_episode_proposal(
        proposal,
        actual_task_outcome=proposal.provenance.get("task_outcome"),
    )
    episode_id = memory_service.save_episode(
        validated.summary,
        validated.event_type,
        source=validated.source,
        confidence=validated.confidence,
        sensitivity=validated.sensitivity,
        project_id=validated.project_id,
        task_run_id=validated.task_run_id,
        provenance=validated.provenance,
        dedup_key_basis=validated.dedup_key_basis,
        authorization=episode_authorization,
    )
    result: dict[str, Any] = {"episode_id": episode_id, "links": []}
    if task_link_authorization is not None and validated.task_run_id:
        lid = memory_service.create_memory_link(
            "episode", episode_id,
            "task_run", validated.task_run_id,
            "relates_to_task_run",
            provenance={"task_run_id": validated.task_run_id},
            confidence=validated.confidence,
            authorization=task_link_authorization,
        )
        result["links"].append(lid)
    if project_link_authorization is not None and validated.project_id:
        lid = memory_service.create_memory_link(
            "episode", episode_id,
            "project", validated.project_id,
            "relates_to_project",
            provenance={"project_id": validated.project_id},
            confidence=validated.confidence,
            authorization=project_link_authorization,
        )
        result["links"].append(lid)
    return result
