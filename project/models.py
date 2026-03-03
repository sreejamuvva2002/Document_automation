from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Decision(str, Enum):
    VERIFIED = "VERIFIED"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


@dataclass(slots=True)
class Document:
    id: str
    source_path: Path
    text: str
    length: int


@dataclass(slots=True)
class FilterResult:
    accepted: bool
    reason: str


@dataclass(slots=True)
class LLMJudgment:
    relevant: bool
    confidence: float
    reason: str


@dataclass(slots=True)
class ScoredDocument:
    doc: Document
    semantic_score: float
    llm_confidence: float
    final_score: float
    decision: Decision
    reason: str
    predicted_relevant: bool
    ground_truth_relevant: bool | None = None
