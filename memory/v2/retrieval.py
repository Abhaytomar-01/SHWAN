"""Deterministic hybrid retrieval over already-decrypted in-memory records."""
import re
from .models import MemoryFact, RetrievalResult
from .importance import importance_score
from .normalization import lexical_score, normalize_text, tokens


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
