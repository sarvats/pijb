"""Detector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pijb.types import Prediction


class Detector(ABC):
    """Anything that scores text for prompt injection / jailbreak risk."""

    name: str = "detector"
    threshold: float = 0.5

    @abstractmethod
    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        """Score many texts. Implementations should batch for speed."""

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]
