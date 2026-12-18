from dataclasses import dataclass
from enum import StrEnum


class Action(StrEnum):
    ALLOW = "allow"
    FLAG = "flag"
    BLOCK = "block"


@dataclass(frozen=True)
class Verdict:
    stage: str
    action: Action
    reason: str = ""
    score: float | None = None
    latency_ms: float = 0.0
