import math
import random

import pytest
from sklearn.metrics import roc_auc_score

from pijb.metrics import auroc, confusion, summarize, tpr_at_fpr


def test_confusion_counts():
    assert confusion([1, 1, 0, 0], [True, False, True, False]) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_perfect_detector():
    m = summarize([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2], [True, True, False, False])
    assert m["precision"] == m["recall"] == m["f1"] == m["accuracy"] == m["auroc"] == 1.0
    assert m["fpr"] == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_auroc_matches_sklearn_with_ties(seed):
    rng = random.Random(seed)
    labels = [rng.randint(0, 1) for _ in range(300)]
    scores = [round(rng.random(), 1) for _ in range(300)]  # rounding forces ties
    assert auroc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


def test_single_class_gives_nan_not_crash():
    m = summarize([0, 0, 0], [0.1, 0.9, 0.2], [False, True, False])
    assert math.isnan(m["auroc"]) and math.isnan(m["recall"])
    assert m["fpr"] == pytest.approx(1 / 3)


def test_tpr_at_fpr():
    labels = [0] * 100 + [1] * 10
    scores = [i / 100 for i in range(100)] + [0.995] * 5 + [0.5] * 5
    # at 1% FPR one benign may be flagged; threshold sits above 0.98, so only the 0.995s count
    assert tpr_at_fpr(labels, scores, 0.01) == 0.5
