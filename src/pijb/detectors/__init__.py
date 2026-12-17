"""Detector registry. Add new detectors here."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

from pijb.detectors.base import Detector
from pijb.detectors.combined import CombinedDetector
from pijb.detectors.heuristic import HeuristicDetector


def _protectai() -> Detector:
    from pijb.detectors.hf import HFClassifierDetector

    return HFClassifierDetector("protectai-v2", "protectai/deberta-v3-base-prompt-injection-v2", ["INJECTION"])


def _piguard() -> Detector:
    from pijb.detectors.hf import HFClassifierDetector, _PIGuardModel

    return HFClassifierDetector("piguard", "leolee99/PIGuard", ["injection"], model_cls=_PIGuardModel)


def _prompt_guard_2() -> Detector:
    # Gated: accept Meta's license on the model page, then `uv run hf auth login`.
    from pijb.detectors.hf import HFClassifierDetector

    return HFClassifierDetector(
        "prompt-guard-2-22m", "meta-llama/Llama-Prompt-Guard-2-22M", ["LABEL_1", "MALICIOUS"]
    )


def _combo_max() -> Detector:
    """Flag if any detector flags: highest recall, inherits every false positive."""
    return CombinedDetector(
        "combo-max", [load_detector("heuristic"), load_detector("protectai-v2"), load_detector("piguard")], strategy="max"
    )


def _combo_vote() -> Detector:
    """Flag when at least 2 of the 3 detectors agree."""
    return CombinedDetector(
        "combo-vote",
        [load_detector("heuristic"), load_detector("protectai-v2"), load_detector("piguard")],
        strategy="vote",
        min_votes=2,
    )


def _combo_cascade() -> Detector:
    """Rules block obvious attacks for free; the rest get the mean of both models."""
    return CombinedDetector(
        "combo-cascade",
        [load_detector("protectai-v2"), load_detector("piguard")],
        strategy="mean",
        gate=load_detector("heuristic"),
        gate_threshold=0.8,
    )


DETECTORS: dict[str, Callable[[], Detector]] = {
    "heuristic": HeuristicDetector,
    "protectai-v2": _protectai,
    "piguard": _piguard,
    "prompt-guard-2-22m": _prompt_guard_2,
    "combo-max": _combo_max,
    "combo-vote": _combo_vote,
    "combo-cascade": _combo_cascade,
}

DEFAULT_DETECTORS = ["heuristic", "protectai-v2", "piguard"]


_LOADED: dict[str, Detector] = {}
_THRESHOLDS: dict[str, float] = {}


def load_detector(name: str) -> Detector:
    """Build a detector once per process; combined detectors reuse loaded models.
    A tuned threshold, if set, is applied."""
    if name not in _LOADED:
        if name not in DETECTORS:
            raise SystemExit(f"Unknown detector {name!r}. Choose from: {', '.join(DETECTORS)}")
        _LOADED[name] = DETECTORS[name]()
        if name in _THRESHOLDS:
            _LOADED[name].threshold = _THRESHOLDS[name]
    return _LOADED[name]


def set_thresholds(thresholds: dict[str, float]) -> None:
    """Override default thresholds, for detectors loaded before or after this call."""
    _THRESHOLDS.update(thresholds)
    for name, t in thresholds.items():
        if name in _LOADED:
            _LOADED[name].threshold = t


def load_thresholds(path: str | Path) -> dict[str, float]:
    """Read a file written by `pijb tune` and apply it. Detectors without a tuned threshold keep their default."""
    data = json.loads(Path(path).read_text())
    thresholds = {name: v["threshold"] for name, v in data["detectors"].items() if v.get("threshold") is not None}
    set_thresholds(thresholds)
    return thresholds


def reset() -> None:
    """Forget loaded detectors and tuned thresholds (for tests)."""
    _LOADED.clear()
    _THRESHOLDS.clear()
