"""Deterministic hybrid retrieval over already-decrypted in-memory records."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import re
from typing import Any

from security.audit import record_security_event
from .control import is_current
from .models import MemoryFact, RetrievalResult
from .importance import importance_score
from .normalization import lexical_score, normalize_text, tokens
from .projects import resolve_project


ATTRIBUTE_ALIASES = {
    "favourite programming language": ("favourite programming language", "favorite programming language", "programming language", "coding language"),
    "favourite game": ("favourite game", "favorite game", "game"),
    "name": ("my name", "who am i", "name"),
}

def _attribute_hint(query: str) -> str:
    q = normalize_text(query)
    if re.search(r"\b(?:working on|building|developing|creating)\b", q):
        return "project"
    if re.search(r"\b(?:learning|studying|study|studies)\b", q):
        return "learning"
    if re.search(r"\b(?:goals?|aims?|objectives?|trying to achieve)\b", q):
        return "goal"
    for attribute, aliases in ATTRIBUTE_ALIASES.items():
        if any(re.search(rf"\b{re.escape(alias)}\b", q) for alias in aliases):
            return attribute
    fav_match = re.search(r"\b(?:favourite|favorite)\s+([a-z]+)\b", q)
    if fav_match:
        return f"favourite {fav_match.group(1)}"
    return ""

def _coerce(record) -> MemoryFact:
    if isinstance(record, MemoryFact):
        return record
    content = str(record.get("content") or "")
    return MemoryFact(
        content=content,
        memory_type=record.get("memory_type") or "general",
        subject=record.get("subject") or "",
        attribute=record.get("attribute") or "",
        value=record.get("value") or "",
        status=record.get("status") or "unknown",
        source_memory_id=record.get("id"),
    )

def retrieve(query: str, records, limit: int = 5) -> list[RetrievalResult]:
    """Rank by exact attribute, metadata, lexical overlap and source text.

    Embeddings can be layered in later; this baseline never calls Ollama.
    """
    q = normalize_text(query)
    if not q or limit <= 0:
        return []
    hint = _attribute_hint(query)
    results = []
    for raw in records:
        fact = _coerce(raw)
        content = normalize_text(fact.content)
        metadata = normalize_text(" ".join((fact.subject, fact.attribute, fact.value, fact.memory_type)))
        score = 0.65 * lexical_score(q, content) + 0.35 * lexical_score(q, metadata)
        reasons = []
        if hint:
            attr = normalize_text(fact.attribute)
            subj = normalize_text(fact.subject)
            if hint == attr or hint in attr or (hint == "favourite programming language" and "programming language" in subj):
                score += 0.65
                reasons.append("attribute_match")
            elif hint == "favourite game" and ("game" in attr or "game" in subj):
                score += 0.65
                reasons.append("attribute_match")
            elif hint == "name" and attr == "name":
                score += 0.65
                reasons.append("attribute_match")
            else:
                score *= 0.35
        if tokens(query) & tokens(fact.value):
            reasons.append("value_match")
        if score > 0:
            results.append(RetrievalResult(fact=fact, score=min(score, 1.0), reasons=tuple(reasons)))
    # Importance breaks close relevance ties without admitting unrelated facts.
    return sorted(results, key=lambda r: r.score + 0.04 * importance_score(r.fact) / 100,
                  reverse=True)[:limit]


# ---------------------------------------------------------------------------
# Unified Memory 2.0 Retrieval
# ---------------------------------------------------------------------------

_INACTIVE_STATUSES = frozenset({"past", "archived", "superseded", "soft_deleted"})
_SENSITIVE_LEVELS = frozenset({"sensitive", "restricted"})


@dataclass(frozen=True)
class UnifiedHit:
    item_type: str  # "memory" | "episode" | "project"
    item_id: str
    content: str
    score: float
    project_id: str | None = None
    sensitivity: str = "normal"
    confidence: float = 0.6
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class UnifiedRetrievalResult:
    hits: tuple[UnifiedHit, ...] = ()
    clarification_needed: bool = False
    ambiguous_projects: tuple[str, ...] = ()
    resolved_project_ids: tuple[str, ...] = ()
    conflict_detected: bool = False
    conflicting_attributes: tuple[str, ...] = ()
    conflict_options: tuple[dict[str, Any], ...] = ()


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _is_valid_now(record: dict[str, Any], now: datetime) -> bool:
    status = str(record.get("status") or "current").casefold()
    if status in _INACTIVE_STATUSES:
        return False
    if not is_current(record, now=now.replace(tzinfo=None)):
        return False
    valid_from = _parse_iso(record.get("valid_from"))
    valid_until = _parse_iso(record.get("valid_until"))
    if valid_from and now < valid_from:
        return False
    if valid_until and now > valid_until:
        return False
    return True


def _recency_bonus(timestamp: str | None, now: datetime) -> float:
    dt = _parse_iso(timestamp)
    if dt is None:
        return 0.0
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    if age_days <= 7:
        return 0.06
    if age_days <= 30:
        return 0.03
    if age_days <= 90:
        return 0.01
    return 0.0


def sensitive_query_request(query: str, *, scope: str = "sensitive_memory_read") -> dict[str, str]:
    """Canonical grant-binding payload for sensitive memory reads (no raw query stored)."""
    digest = hashlib.sha256(normalize_text(query or "").encode("utf-8")).hexdigest()
    return {"query_hash": digest, "scope": scope}


def _consume_sensitive_read_grant(
    grant,
    query: str,
    *,
    resource_id=None,
    expected_request_id: str | None = None,
    expected_policy_version: str | None = None,
) -> bool:
    """Validate a genuine, single-use, query-bound AuthorizationGrant for sensitive reads.

    Booleans, arbitrary objects, wrong-scope, wrong-query, wrong-policy-version,
    expired, or reused grants are strictly rejected. Audit write failure fails
    closed. Never logs raw query or memory content.
    """
    from memory.authorization import MemoryWriteGrant, consume_memory_write_grant

    if not isinstance(grant, MemoryWriteGrant):
        try:
            record_security_event(
                "sensitive_memory_read_denied",
                operation="read_sensitive_memory",
                decision="denied",
                reason_code="non_grant_authorization",
                source="memory_retrieval",
            )
        except Exception:
            pass
        return False
    request = sensitive_query_request(query)
    ok = consume_memory_write_grant(
        grant,
        "read_sensitive_memory",
        request,
        resource_id=resource_id,
        expected_request_id=expected_request_id,
        expected_policy_version=expected_policy_version,
    )
    if ok:
        # Fail closed if mandatory audit recording fails.
        record_security_event(
            "sensitive_memory_read_granted",
            operation="read_sensitive_memory",
            request_id=grant.request_id,
            grant_id=grant.grant_id,
            decision="approved",
            source=grant.source,
            policy_version=grant.policy_version,
        )
    else:
        try:
            record_security_event(
                "sensitive_memory_read_denied",
                operation="read_sensitive_memory",
                request_id=grant.request_id,
                grant_id=grant.grant_id,
                decision="denied",
                reason_code="invalid_expired_reused_or_mismatched_grant",
                source=grant.source,
                policy_version=grant.policy_version,
            )
        except Exception:
            pass
    return ok


def _sensitivity_allowed(level: str, *, sensitive_authorized: bool) -> bool:
    norm = (level or "normal").strip().casefold()
    if norm in _SENSITIVE_LEVELS:
        return sensitive_authorized
    return True


def _confidence_weight(raw: Any) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0.0, min(1.0, float(raw)))
    return 0.6  # conservative legacy default, never 1.0


def retrieve_unified(
    query: str,
    *,
    memories: list[dict] | tuple[dict, ...] = (),
    episodes: list[dict] | tuple[dict, ...] = (),
    projects: list[dict] | tuple[dict, ...] = (),
    links: list[dict] | tuple[dict, ...] = (),
    semantic_scores: dict[tuple[str, str], float] | None = None,
    active_project_id: str | None = None,
    sensitive_access_authorization=None,
    expected_request_id: str | None = None,
    expected_policy_version: str | None = None,
    limit: int = 5,
    min_score: float = 0.2,
    now: datetime | None = None,
) -> UnifiedRetrievalResult:
    """Project-aware, capability-gated retrieval across memories, episodes, and projects.

    Sensitive/restricted items are ALWAYS excluded unless the caller supplies a
    genuine, single-use, query-bound ``AuthorizationGrant`` for
    ``read_sensitive_memory``. Booleans and invalid grants raise
    ``PermissionError`` (fail-closed) without revealing protected records.
    """
    from memory import database as _db

    sensitive_authorized = False
    if sensitive_access_authorization is _db._PREVERIFIED_SENSITIVE_READ:
        sensitive_authorized = True
    elif sensitive_access_authorization is not None:
        if not _consume_sensitive_read_grant(
            sensitive_access_authorization,
            query,
            expected_request_id=expected_request_id,
            expected_policy_version=expected_policy_version,
        ):
            raise PermissionError(
                "A valid, single-use authorization grant is required to read sensitive memories."
            )
        sensitive_authorized = True

    q_norm = normalize_text(query or "")
    if not q_norm or limit <= 0:
        return UnifiedRetrievalResult()

    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    # Build combined project candidate list (explicit projects + unlinked legacy project memories).
    known_proj_ids = {str(p.get("project_id")) for p in projects if p.get("project_id")}
    legacy_project_records = [
        m for m in memories
        if (m.get("category") == "project" or m.get("memory_type") == "project")
        and not m.get("project_id")
        and _is_valid_now(m, current_time)
    ]
    all_proj_candidates = list(projects) + [
        {
            "project_id": f"legacy:{m.get('id')}",
            "name": m.get("value") or m.get("subject") or "",
            "subject": m.get("subject") or "",
        }
        for m in legacy_project_records
        if f"legacy:{m.get('id')}" not in known_proj_ids
    ]

    resolution = resolve_project(
        query,
        all_proj_candidates,
        active_project_id=active_project_id,
    )
    if resolution.status == "ambiguous":
        # Ask for clarification instead of leaking either project's memories.
        return UnifiedRetrievalResult(
            hits=(),
            clarification_needed=True,
            ambiguous_projects=resolution.candidate_names,
            resolved_project_ids=resolution.project_ids,
        )

    allowed_proj_ids = set(resolution.project_ids)
    allow_all_projects = resolution.status == "overview"
    hint = _attribute_hint(query)

    def _project_ok(record_proj_id: str | None, is_project_item: bool, legacy_id=None) -> bool:
        if not is_project_item and not record_proj_id:
            return True
        if allow_all_projects:
            return True
        if resolution.status == "unique":
            if record_proj_id and str(record_proj_id) in allowed_proj_ids:
                return True
            if legacy_id is not None and f"legacy:{legacy_id}" in allowed_proj_ids:
                return True
            return False
        # non_project or unmatched specific project query: exclude project-scoped items.
        return False

    # Precompute active relationship boost targets only for same-scope items.
    supported_targets: set[tuple[str, str]] = set()
    for link in links:
        if link.get("status", "active") != "active":
            continue
        if link.get("relation_type") in ("supports", "derived_from", "relates_to_project"):
            supported_targets.add((str(link.get("source_type")), str(link.get("source_id"))))
            supported_targets.add((str(link.get("target_type")), str(link.get("target_id"))))

    sem_map = semantic_scores or {}
    hits: list[UnifiedHit] = []
    seen_text: set[str] = set()

    def _consider(item_type: str, item_id: str, text: str, meta_text: str, *,
                  proj_id: str | None, sensitivity: str, conf_raw: Any,
                  ts: str | None, attr: str = "", value: str = "",
                  is_project_item: bool = False, legacy_id=None) -> None:
        if not text.strip():
            return
        if not _sensitivity_allowed(sensitivity, sensitive_authorized=sensitive_authorized):
            return
        if not _project_ok(proj_id, is_project_item, legacy_id=legacy_id):
            return
        dedup = normalize_text(text)
        if dedup in seen_text:
            return

        reasons: list[str] = []
        lex_c = lexical_score(q_norm, text)
        lex_m = lexical_score(q_norm, meta_text)
        score = 0.6 * lex_c + 0.35 * lex_m
        if lex_c > 0 or lex_m > 0:
            reasons.append("lexical")

        if q_norm and normalize_text(text) == q_norm:
            score += 0.5
            reasons.append("exact")
        if value and (tokens(query) & tokens(value)):
            score += 0.15
            reasons.append("value_match")
        if hint and attr:
            norm_attr = normalize_text(attr)
            if hint == norm_attr or hint in norm_attr:
                score += 0.45
                reasons.append("attribute_match")
            else:
                score *= 0.4

        sem = sem_map.get((item_type, item_id))
        if isinstance(sem, (int, float)) and not isinstance(sem, bool) and sem > 0:
            score = max(score, 0.7 * min(1.0, float(sem)) + 0.3 * score)
            reasons.append("semantic")

        if resolution.status == "unique" and is_project_item:
            score += 0.25
            reasons.append("project_match")
        elif resolution.status == "overview" and is_project_item:
            score = max(score, 0.4)
            reasons.append("project_overview")

        conf = _confidence_weight(conf_raw)
        if score <= 0:
            return
        # Apply confidence scaling conservatively + small recency and link boosts.
        score = score * (0.7 + 0.3 * conf) + _recency_bonus(ts, current_time)
        if (item_type, item_id) in supported_targets:
            score += 0.03
            reasons.append("linked")

        if score < min_score:
            return
        seen_text.add(dedup)
        hits.append(
            UnifiedHit(
                item_type=item_type,
                item_id=item_id,
                content=text,
                score=round(min(score, 1.0), 4),
                project_id=proj_id,
                sensitivity=(sensitivity or "normal").casefold(),
                confidence=conf,
                reasons=tuple(reasons),
            )
        )

    for m in memories:
        if not _is_valid_now(m, current_time):
            continue
        is_proj = m.get("category") == "project" or m.get("memory_type") == "project" or bool(m.get("project_id"))
        _consider(
            "memory",
            str(m.get("id", "")),
            str(m.get("content") or ""),
            " ".join(str(m.get(k) or "") for k in ("subject", "attribute", "value", "memory_type")),
            proj_id=m.get("project_id"),
            sensitivity=str(m.get("sensitivity") or "normal"),
            conf_raw=m.get("confidence"),
            ts=m.get("updated_at") or m.get("created_at"),
            attr=str(m.get("attribute") or ""),
            value=str(m.get("value") or ""),
            is_project_item=is_proj,
            legacy_id=m.get("id"),
        )

    for ep in episodes:
        if not _is_valid_now(ep, current_time):
            continue
        _consider(
            "episode",
            str(ep.get("episode_id", "")),
            str(ep.get("summary") or ""),
            f"{ep.get('event_type', '')} {ep.get('source', '')}",
            proj_id=ep.get("project_id"),
            sensitivity=str(ep.get("sensitivity") or "normal"),
            conf_raw=ep.get("confidence"),
            ts=ep.get("updated_at") or ep.get("created_at"),
            is_project_item=bool(ep.get("project_id")),
        )

    for proj in projects:
        if str(proj.get("status") or "active").casefold() == "archived":
            continue
        desc = proj.get("description") or ""
        name = proj.get("name") or ""
        _consider(
            "project",
            str(proj.get("project_id", "")),
            f"{name}: {desc}".strip(": ") if desc else str(name),
            f"project {name} {desc}",
            proj_id=str(proj.get("project_id", "")),
            sensitivity="normal",
            conf_raw=0.9,
            ts=proj.get("updated_at") or proj.get("created_at"),
            value=str(name),
            is_project_item=True,
        )

    # Deterministic tie-breaking: score desc, confidence desc, type, item_id asc.
    hits.sort(key=lambda h: (-h.score, -h.confidence, h.item_type, h.item_id))

    # Detect contradictory active single-valued attributes (e.g. name, favourite *).
    # Suppress conflicting records so contradictory facts never silently enter LLM context.
    mem_by_id = {str(m.get("id", "")): m for m in memories}
    attr_values: dict[tuple[str | None, str], dict[str, list[int]]] = {}
    for idx, hit in enumerate(hits):
        if hit.item_type != "memory":
            continue
        rec = mem_by_id.get(hit.item_id)
        if not rec:
            continue
        norm_attr = normalize_text(rec.get("attribute") or "")
        norm_val = normalize_text(rec.get("value") or "")
        if not norm_attr or not norm_val:
            continue
        if norm_attr == "name" or norm_attr.startswith("favourite "):
            # When the query explicitly targets a specific attribute (e.g. "favourite food"),
            # do not pull in unrelated conflicting attributes (e.g. "favourite drink").
            if hint and (hint == "name" or hint.startswith("favourite ")) and norm_attr != hint:
                continue
            key = (hit.project_id, norm_attr)
            attr_values.setdefault(key, {}).setdefault(norm_val, []).append(idx)

    conflicted_indices: set[int] = set()
    conflicting_attrs: list[str] = []
    conflict_options: list[dict[str, Any]] = []
    seen_option_ids: set[str] = set()
    for (_, attr_name), val_map in attr_values.items():
        if len(val_map) > 1:
            conflicting_attrs.append(attr_name)
            for idxs in val_map.values():
                conflicted_indices.update(idxs)
                for idx in idxs:
                    hit = hits[idx]
                    if hit.item_id in seen_option_ids:
                        continue
                    seen_option_ids.add(hit.item_id)
                    rec = mem_by_id.get(hit.item_id) or {}
                    conflict_options.append({
                        "id": int(hit.item_id) if hit.item_id.isdigit() else hit.item_id,
                        "attribute": attr_name,
                        "value": str(rec.get("value") or ""),
                        "project_id": hit.project_id,
                        "source": str(rec.get("source") or "unknown"),
                        "created_at": str(rec.get("created_at") or ""),
                        "updated_at": str(rec.get("updated_at") or rec.get("created_at") or ""),
                    })

    if conflicted_indices:
        filtered_hits = [h for i, h in enumerate(hits) if i not in conflicted_indices]
    else:
        filtered_hits = hits

    return UnifiedRetrievalResult(
        hits=tuple(filtered_hits[:limit]),
        clarification_needed=False,
        resolved_project_ids=resolution.project_ids,
        conflict_detected=bool(conflicting_attrs),
        conflicting_attributes=tuple(sorted(set(conflicting_attrs))),
        conflict_options=tuple(conflict_options),
    )
