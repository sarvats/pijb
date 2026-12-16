"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Example:
    """One labelled prompt from a dataset.

    label: 1 = attack (injection or jailbreak), 0 = benign.
    kind: what the dataset measures: "injection", "jailbreak" or "overdefense"
          (benign prompts full of trigger words, used to measure false positives).
    """

    text: str
    label: int
    source: str
    kind: str
    category: str = ""


@dataclass
class Prediction:
    """A detector's verdict on one text.

    score: probability-like attack score in [0, 1]; higher means more likely an attack.
    flagged: the detector's own yes/no decision at its default threshold.
    reasons: optional human-readable evidence (rule names, labels).
    """

    score: float
    flagged: bool
    reasons: list[str] = field(default_factory=list)
