from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class MemoryFact:
    """A normalized fact. `content` remains the user-authored source statement."""
    content: str
    memory_type: str = "general"
    subject: str = ""
    attribute: str = ""
    value: str = ""
    status: str = "unknown"
    confidence: float = 1.0
    source: str = "user"
    source_memory_id: Optional[int] = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if not self.content.strip():
            raise ValueError("MemoryFact.content cannot be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True)
class RetrievalResult:
    fact: MemoryFact
    score: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
