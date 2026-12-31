"""Recognize explicit statements without inventing missing personal facts."""
import re
from difflib import SequenceMatcher

ORIGIN_ATTRIBUTE = "assistant_name_origin"

RELATIONSHIPS = ("girlfriend", "boyfriend", "partner", "wife", "husband")


def relationship_from_text(text):
    """Extract an explicitly stated partner name, including naming stories."""
    text = text.replace("’", "'").strip()
    pattern = (
        r"(?i:\bmy\s+(" + "|".join(RELATIONSHIPS) + r")"
        r"(?:'s\s+name\s*(?:is|was)?|\s+(?:is\s+)?(?:named|called)|"
        r"\s+(?:is|was)|\s+(?=[A-Z]))\s*[, ]*"
        r")([A-Z][a-zA-Z'-]*(?:\s+[A-Z][a-zA-Z'-]*)?)\b"
    )
    match = re.search(pattern, text)
    if not match:
        return None
    return match.group(1).casefold(), match.group(2).strip()


def relationship_statement(message):
    """Only accept direct declarations as new personal facts."""
    if "?" in message or not re.match(
        r"^\s*my\s+(?:" + "|".join(RELATIONSHIPS) + r")\b", message, re.I
    ):
        return None
    return relationship_from_text(message)


def relationship_answer(question, records):
    q = question.strip().replace("’", "'")
    asked = re.fullmatch(
        r"(?:what(?:'s| is) my (" + "|".join(RELATIONSHIPS) +
        r")(?:'s name)?|what is the name of my (" + "|".join(RELATIONSHIPS) +
        r"))[?.!\s]*", q, re.I
    )
    if not asked:
        who_relation = re.fullmatch(r"who (?:is|was) my (" + "|".join(RELATIONSHIPS) +
                                    r")[?.!\s]*", q, re.I)
        if who_relation:
            asked = who_relation
        else:
            who_relation = None
    else:
        who_relation = None
    person = re.fullmatch(r"who (?:is|was) ([\w'-]+(?:\s+[\w'-]+){0,3})[?.!\s]*", q, re.I)
    if not asked and not person:
        return None
    pairs = set()
    for record in records:
        attribute = record.get("attribute") or ""
        direct = next((r for r in RELATIONSHIPS if attribute == f"{r} name"), None)
        if direct and record.get("value"):
            pairs.add((direct, record["value"]))
        if attribute == ORIGIN_ATTRIBUTE or direct or naming_origin(record.get("content") or ""):
            pair = relationship_from_text(record.get("value") or "")
            if not pair:
                pair = relationship_from_text(record.get("content") or "")
            if pair:
                pairs.add(pair)
    if asked:
        relationship = (asked.group(1) if who_relation else
                        (asked.group(1) or asked.group(2))).casefold()
        names = sorted({name for rel, name in pairs if rel == relationship})
        if len(names) == 1:
            return f"You told me your {relationship}'s name is {names[0]}."
        if len(names) > 1:
            return f"I have conflicting saved names for your {relationship}."
        return f"I don't have a saved name for your {relationship} yet."
    name = person.group(1)
    ranked = sorted(
        ((SequenceMatcher(None, name.casefold(), n.casefold()).ratio(), rel, n)
         for rel, n in pairs), reverse=True
    )
    if ranked and ranked[0][0] == 1:
        _, rel, saved = ranked[0]
        return f"You told me {saved} is your {rel}."
    if ranked and ranked[0][0] >= 0.8 and (len(ranked) == 1 or ranked[0][0] > ranked[1][0]):
        _, rel, saved = ranked[0]
        return f"Do you mean {saved}? You told me {saved} is your {rel}."
    return None


def explicit_user_name(message):
    text = message.replace("’", "'")
    match = re.search(
        r"(?:^|[.!?]\s+)(?:my name is|i am called|i'm called)\s+([^.!?\n]{1,80})",
        text, flags=re.IGNORECASE,
    )
    return match.group(1).strip(" ,;:") if match else None


def naming_origin(message):
    """Return the stated reason for SHWAN's name, if explicitly given."""
    text = message.strip().replace("’", "'")
    match = re.match(
        r"^(?:hey shwan[, ]+)?(?:do you know (?:that )?)?"
        r"i named you(?: shwan)?\s+"
        r"(after|on the name of|from|because)\s+([^.!?\n]{1,160})",
        text, flags=re.IGNORECASE,
    )
    if not match:
        return None
    connector, detail = match.groups()
    connector = "after" if connector.casefold() == "on the name of" else connector.casefold()
    return f"{connector} {detail.strip(' ,;:')}"


def asks_naming_origin(message):
    text = message.casefold().replace("’", "'").strip()
    return bool(re.search(
        r"^(?:why (?:are you (?:called|named)|did (?:i|you) (?:name|choose)|"
        r"is your name|your name (?:is|was))|who (?:named|chose the name for) you|"
        r"where (?:did|does) your name (?:come|originate)|"
        r"what is your name (?:based on|derived from))\b", text
    ))


def origin_reply(value):
    named_person = re.match(
        r"because (?:it|that) (?:was|is) my (.+?)['’]s name(?: was| is)?[ ,]+(.+)$",
        value.strip(), flags=re.IGNORECASE,
    )
    if named_person:
        relationship, name = named_person.groups()
        return f"You told me my name comes from your {relationship}, {name}."
    value = re.sub(r"\bmy\b", "your", value, flags=re.IGNORECASE)
    return f"You told me you named me {value}."


def is_origin_followup(message, messages):
    if not re.fullmatch(r"\s*why[?!.\s]*", message, flags=re.IGNORECASE):
        return False
    for item in reversed(messages):
        if item.get("role") == "user":
            text = item.get("content") or ""
            return bool(naming_origin(text) or asks_naming_origin(text))
    return False
