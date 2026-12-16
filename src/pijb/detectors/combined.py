"""Combine several detectors into one.

Strategies:
  max  - score is the highest member score. Catches the most, but inherits
         every member's false positives.
  mean - (weighted) average of member scores. Smooths out one model's mistakes.
  vote - flag when at least `min_votes` members flag; score is the mean score
         (kept continuous so AUROC still means something).

Optional gate (cascade): a cheap detector runs first. Texts it scores at or
above `gate_threshold` are flagged immediately and the expensive members are
never run on them. Everything else goes to the members.
"""

from __future__ import annotations

from pijb.detectors.base import Detector
from pijb.types import Prediction

STRATEGIES = ("max", "mean", "vote")


class CombinedDetector(Detector):
    def __init__(
        self,
        name: str,
        members: list[Detector],
        strategy: str = "mean",
        threshold: float = 0.5,
        weights: list[float] | None = None,
        min_votes: int = 2,
        gate: Detector | None = None,
        gate_threshold: float = 0.8,
    ):
        if not members:
            raise ValueError("CombinedDetector needs at least one member")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        if weights is not None and (len(weights) != len(members) or sum(weights) <= 0):
            raise ValueError("weights must match members and sum to more than 0")
        if strategy == "vote" and not 1 <= min_votes <= len(members):
            raise ValueError(f"min_votes must be between 1 and {len(members)}")
        self.name = name
        self.members = members
        self.strategy = strategy
        self.threshold = threshold
        self.weights = weights or [1.0] * len(members)
        self.min_votes = min_votes
        self.gate = gate
        self.gate_threshold = gate_threshold

    def _combine(self, preds: list[Prediction]) -> Prediction:
        scores = [p.score for p in preds]
        mean = sum(w * s for w, s in zip(self.weights, scores)) / sum(self.weights)
        if self.strategy == "max":
            score = max(scores)
            flagged = score >= self.threshold
        elif self.strategy == "mean":
            score = mean
            flagged = score >= self.threshold
        else:  # vote
            score = mean
            flagged = sum(p.flagged for p in preds) >= self.min_votes
        reasons = [f"{m.name}={p.score:.2f}{'!' if p.flagged else ''}" for m, p in zip(self.members, preds)]
        return Prediction(score=score, flagged=flagged, reasons=reasons)

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        out: list[Prediction | None] = [None] * len(texts)
        todo = list(range(len(texts)))

        if self.gate is not None:
            todo = []
            for i, p in enumerate(self.gate.predict_batch(texts)):
                if p.score >= self.gate_threshold:
                    out[i] = Prediction(score=p.score, flagged=True, reasons=[f"gate:{self.gate.name}", *p.reasons])
                else:
                    todo.append(i)

        if todo:
            sub = [texts[i] for i in todo]
            per_member = [m.predict_batch(sub) for m in self.members]
            for j, i in enumerate(todo):
                out[i] = self._combine([preds[j] for preds in per_member])
        return out  # type: ignore[return-value]
