"""Detector registry. Add new detectors here."""

from __future__ import annotations

from collections.abc import Callable

from pijb.detectors.base import Detector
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


DETECTORS: dict[str, Callable[[], Detector]] = {
    "heuristic": HeuristicDetector,
    "protectai-v2": _protectai,
    "piguard": _piguard,
    "prompt-guard-2-22m": _prompt_guard_2,
}

DEFAULT_DETECTORS = ["heuristic", "protectai-v2", "piguard"]


def load_detector(name: str) -> Detector:
    try:
        return DETECTORS[name]()
    except KeyError:
        raise SystemExit(f"Unknown detector {name!r}. Choose from: {', '.join(DETECTORS)}") from None
