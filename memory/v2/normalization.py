import re
import unicodedata


def normalize_text(value: str) -> str:
    """Normalize for comparison only; never overwrite the original statement."""
    value = unicodedata.normalize("NFKC", value or "")
    value = value.casefold().strip()
    value = re.sub(r"[^\w\s.+#-]", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def tokens(value: str) -> set[str]:
    return {part for part in normalize_text(value).split() if len(part) > 1}


def exact_duplicate(left: str, right: str) -> bool:
    return normalize_text(left) == normalize_text(right)


def lexical_score(query: str, candidate: str) -> float:
    q, c = tokens(query), tokens(candidate)
    if not q or not c:
        return 0.0
    overlap = len(q & c)
    precision = overlap / len(c)
    recall = overlap / len(q)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
