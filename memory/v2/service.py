"""Pure memory decision helpers. Persistence is intentionally not wired yet."""
from .normalization import exact_duplicate, normalize_text


def classify_relation(incoming: dict, existing: dict) -> str:
    """Return exact_duplicate, same_attribute_conflict, related, or distinct."""
    if exact_duplicate(incoming.get("content", ""), existing.get("content", "")):
        return "exact_duplicate"
    ia = normalize_text(incoming.get("attribute", ""))
    ea = normalize_text(existing.get("attribute", ""))
    isub = normalize_text(incoming.get("subject", ""))
    esub = normalize_text(existing.get("subject", ""))
    if ia and ea and ia == ea and (not isub or not esub or isub == esub):
        iv = normalize_text(incoming.get("value", ""))
        ev = normalize_text(existing.get("value", ""))
        return "same_attribute_conflict" if iv and ev and iv != ev else "related"
    return "distinct"


def plan_fact_decision(incoming: dict, existing_records: list[dict]) -> dict:
    relations = [
        {"id": record.get("id"), "relation": classify_relation(incoming, record)}
        for record in existing_records
    ]
    if any(item["relation"] == "exact_duplicate" for item in relations):
        decision = "do_not_duplicate"
    elif any(item["relation"] == "same_attribute_conflict" for item in relations):
        decision = "request_user_confirmation"
    else:
        decision = "save_as_distinct"
    return {"decision": decision, "matches": relations}
