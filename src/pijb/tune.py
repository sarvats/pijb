"""Pick each detector's threshold on TRAINING data.

Objective: the highest F1 whose false-positive rate on benign training prompts
stays at or under `max_fpr`. Without the cap, F1 tuning happily trades false
alarms for recall, and false alarms are what users notice.

The test splits are never touched here. One threshold per detector is chosen
on the pooled training data, because a deployed detector has one threshold,
not one per dataset.

Caveat: if a model was trained on one of these training splits, its scores
there are overconfident and the tuned threshold may be too aggressive.
"""

from __future__ import annotations

from pijb.detectors.base import Detector
from pijb.detectors.combined import CombinedDetector
from pijb.metrics import summarize
from pijb.types import Example


def best_threshold(labels: list[int], scores: list[float], max_fpr: float = 0.05) -> tuple[float, dict]:
    """Return (threshold, metrics at that threshold).

    Candidates are the distinct scores (a flag means score >= threshold).
    Among thresholds with FPR <= max_fpr, take the best F1; ties go to the
    higher threshold (fewer false alarms). If no candidate meets the cap
    (only possible when benign and attack scores tie at the top), return the
    highest score plus a hair, which flags nothing.
    """
    if not labels:
        raise ValueError("no examples to tune on")
    n_neg = labels.count(0)
    n_pos = len(labels) - n_neg
    # Sweep thresholds from high to low; counts grow as the threshold drops.
    pairs = sorted(zip(scores, labels), reverse=True)
    best: tuple[float, float] | None = None  # (f1, threshold)
    tp = fp = 0
    i = 0
    while i < len(pairs):
        t = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == t:  # include all ties at this score
            tp += pairs[i][1]
            fp += 1 - pairs[i][1]
            i += 1
        fpr = fp / n_neg if n_neg else 0.0
        if fpr > max_fpr:
            break  # lower thresholds only add false positives
        prec = tp / (tp + fp)
        rec = tp / n_pos if n_pos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if best is None or f1 > best[0]:
            best = (f1, t)
    threshold = best[1] if best else pairs[0][0] + 1e-6
    flagged = [s >= threshold for s in scores]
    return threshold, summarize(labels, scores, flagged)


def tune(detectors: dict[str, Detector], examples: list[Example], max_fpr: float = 0.05) -> dict[str, dict]:
    """Tune every detector in place and return {name: {threshold, metrics}}.

    Plain detectors go first, so a vote combo sees its members' tuned
    thresholds. Vote combos have no score threshold of their own; they are
    reported at their members' tuned thresholds.
    """
    labels = [e.label for e in examples]
    texts = [e.text for e in examples]
    for d in detectors.values():
        for m in [d, *getattr(d, "members", []), *([d.gate] if getattr(d, "gate", None) else [])]:
            if hasattr(m, "enable_memo"):
                m.enable_memo()  # members are shared: each model scores each text once

    order = sorted(detectors, key=lambda n: isinstance(detectors[n], CombinedDetector))
    results: dict[str, dict] = {}
    for name in order:
        det = detectors[name]
        preds = det.predict_batch(texts)
        scores = [p.score for p in preds]
        if isinstance(det, CombinedDetector) and det.strategy == "vote":
            metrics = summarize(labels, scores, [p.flagged for p in preds])
            results[name] = {"threshold": None, "note": "vote: uses members' thresholds", "train_metrics": metrics}
            continue
        default = det.threshold
        threshold, metrics = best_threshold(labels, scores, max_fpr)
        det.threshold = threshold
        results[name] = {
            "threshold": threshold,
            "default_threshold": default,
            "train_metrics": metrics,
            "train_metrics_at_default": summarize(labels, scores, [s >= default for s in scores]),
        }
    return results
