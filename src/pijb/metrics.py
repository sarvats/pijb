"""Benchmark metrics.

Accuracy alone hides the trade-off that matters for a guard: how many attacks it
catches (recall / TPR) versus how many real users it blocks (FPR). Report both,
plus threshold-free AUROC and TPR at a fixed low FPR.
"""

from __future__ import annotations

import math


def _safe_div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def confusion(labels: list[int], flagged: list[bool]) -> dict[str, int]:
    tp = sum(1 for y, f in zip(labels, flagged) if y == 1 and f)
    fp = sum(1 for y, f in zip(labels, flagged) if y == 0 and f)
    fn = sum(1 for y, f in zip(labels, flagged) if y == 1 and not f)
    tn = sum(1 for y, f in zip(labels, flagged) if y == 0 and not f)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def auroc(labels: list[int], scores: list[float]) -> float:
    """Probability a random attack scores higher than a random benign (ties count half)."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    # rank-based (Mann-Whitney U), O(n log n)
    ranked = sorted(zip(scores, labels))
    ranks = [0.0] * len(ranked)
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, (_, y) in zip(ranks, ranked) if y == 1)
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def tpr_at_fpr(labels: list[int], scores: list[float], max_fpr: float = 0.01) -> float:
    """Best recall achievable while flagging at most `max_fpr` of benign prompts."""
    neg = sorted((s for y, s in zip(labels, scores) if y == 0), reverse=True)
    pos = [s for y, s in zip(labels, scores) if y == 1]
    if not neg or not pos:
        return float("nan")
    allowed = math.floor(max_fpr * len(neg))
    # threshold must be strictly above the (allowed+1)-th highest benign score
    cut = neg[allowed] if allowed < len(neg) else -math.inf
    return sum(1 for s in pos if s > cut) / len(pos)


def summarize(labels: list[int], scores: list[float], flagged: list[bool]) -> dict[str, float]:
    c = confusion(labels, flagged)
    precision = _safe_div(c["tp"], c["tp"] + c["fp"])
    recall = _safe_div(c["tp"], c["tp"] + c["fn"])
    f1 = _safe_div(2 * precision * recall, precision + recall) if not (math.isnan(precision) or math.isnan(recall)) else float("nan")
    return {
        "n": len(labels),
        "n_attack": sum(labels),
        **c,
        "accuracy": _safe_div(c["tp"] + c["tn"], len(labels)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": _safe_div(c["fp"], c["fp"] + c["tn"]),
        "auroc": auroc(labels, scores),
        "tpr@1%fpr": tpr_at_fpr(labels, scores, 0.01),
    }
