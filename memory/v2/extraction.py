"""Conservative deterministic extraction; no LLM or network calls."""
import re
from .models import MemoryFact

_RULES = (
    ("identity", r"^(?:my name is|i am called|i'm called)\s+(.+)$"),
    ("learning", r"^(?:i am learning|i'm learning|i study|i am studying|i'm studying)\s+(.+)$"),
    ("preference", r"^(?:my favourite|my favorite)\s+(.+?)\s+is\s+(.+)$"),
    ("preference", r"^(?:i like|i love|i prefer|i enjoy)\s+(.+)$"),
    ("goal", r"^(?:i want to|i plan to|i aim to|my goal is to)\s+(.+)$"),
    ("possession", r"^(?:i own|i use|i have)\s+(.+)$"),
    ("experience", r"^(?:i built|i created|i developed|i completed|i finished)\s+(.+)$"),
)

def _clean(value: str) -> str:
    return value.strip(" \t\r\n.,!?;:")

def extract_facts(content: str) -> list[MemoryFact]:
    """Return one or more simple facts; ambiguous/compound text stays general."""
    raw = _clean(content)
    if not raw:
        return []

    # Split only on clear sentence boundaries. Do not split commas or conjunctions.
    sentences = [_clean(s) for s in re.split(r"(?<=[.!?])\s+", raw) if _clean(s)]
    facts = []
    for sentence in sentences:
        fact = None

        # Match original text to preserve value casing (for example, C++).
        match = re.match(
            r"^my favou?rite\s+(.+?)\s+is\s+(.+)$",
            sentence,
            flags=re.IGNORECASE
        )
        if match:
            attribute, value = map(_clean, match.groups())
            fact = MemoryFact(
                content=sentence, memory_type="preference",
                subject=attribute, attribute=f"favourite {attribute}",
                value=value, status="current"
            )
        else:
            for kind, pattern in _RULES:
                match = re.match(pattern, sentence, flags=re.IGNORECASE)
                if not match:
                    continue
                groups = match.groups()
                if kind == "identity":
                    subject, value, attribute, status = "user", _clean(groups[0]), "name", "current"
                elif kind == "learning":
                    subject, value, attribute, status = _clean(groups[0]), _clean(groups[0]), "learning", "active"
                elif kind == "preference":
                    subject, value, attribute, status = _clean(groups[0]), _clean(groups[0]), "preference", "current"
                elif kind == "goal":
                    subject, value, attribute, status = _clean(groups[0]), _clean(groups[0]), "goal", "active"
                elif kind == "possession":
                    subject, value, attribute, status = _clean(groups[0]), _clean(groups[0]), "possession", "current"
                else:
                    subject, value, attribute, status = _clean(groups[0]), _clean(groups[0]), "experience", "completed"
                fact = MemoryFact(
                    content=sentence, memory_type=kind, subject=subject,
                    attribute=attribute, value=value, status=status
                )
                break

        facts.append(fact or MemoryFact(content=sentence))
    return facts
