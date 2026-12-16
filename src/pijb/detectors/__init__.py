"""Detector registry. Add new detectors here."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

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


@cache
def load_detector(name: str) -> Detector:
    """Build a detector once per process; combined detectors reuse loaded models."""
    try:
        return DETECTORS[name]()
    except KeyError:
        raise SystemExit(f"Unknown detector {name!r}. Choose from: {', '.join(DETECTORS)}") from None
