"""Rank facts by likely long-term usefulness. Scores never authorize saving."""
from collections.abc import Mapping


def importance_score(fact):
    def field(name):
        value = fact.get(name) if isinstance(fact, Mapping) else getattr(fact, name, None)
        return str(value or "").strip().casefold()

    kind = field("type") or field("memory_type")
    attribute = field("attribute")
    if kind == "temporary":
        return 20
    if attribute == "name":
        return 100
    if attribute in ("goal", "project"):
        return 85
    if attribute == "learning":
        return 75
    if attribute.startswith("favourite ") or attribute == "likes":
        return 65
    return {"personal": 70, "goal": 85, "project": 85,
            "learning": 75, "preference": 60}.get(kind, 40)


def prioritize_facts(facts):
    """Keep the original order for equal scores."""
    return sorted(facts, key=importance_score, reverse=True)
