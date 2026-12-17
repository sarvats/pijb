import json

import pytest

import pijb.detectors as registry
from pijb.datasets import TUNABLE_DATASETS, load_examples
from pijb.detectors.base import Detector
from pijb.detectors.combined import CombinedDetector
from pijb.tune import best_threshold, tune
from pijb.types import Example, Prediction


class Stub(Detector):
    def __init__(self, name, scores, threshold=0.5):
        self.name, self.scores, self.threshold = name, scores, threshold
        self.calls = 0

    def predict_batch(self, texts):
        self.calls += 1
        return [Prediction(self.scores[t], self.scores[t] >= self.threshold) for t in texts]


@pytest.fixture(autouse=True)
def clean_registry():
    registry.reset()
    yield
    registry.reset()


# ---- best_threshold

def test_separable_data_gets_perfect_threshold():
    t, m = best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
    assert t == 0.3 and m["f1"] == 1.0 and m["fpr"] == 0.0


def test_lowers_threshold_when_attacks_score_low():
    # attacks score 0.2-0.3: the default 0.5 catches none of them
    labels = [0] * 20 + [1] * 5
    scores = [0.01] * 20 + [0.2, 0.22, 0.25, 0.28, 0.3]
    t, m = best_threshold(labels, scores)
    assert t == 0.2 and m["recall"] == 1.0


def test_fpr_cap_is_respected():
    # the only way to catch the last attack is to flag 3 of 20 benign (15% > 5%)
    labels = [0] * 20 + [1] * 4
    scores = [0.0] * 17 + [0.4, 0.45, 0.5] + [0.9, 0.9, 0.9, 0.3]
    t, m = best_threshold(labels, scores, max_fpr=0.05)
    assert m["fpr"] <= 0.05
    assert t == 0.9 and m["recall"] == 0.75


def test_ties_are_flagged_together():
    t, m = best_threshold([0, 1, 1], [0.5, 0.5, 0.9], max_fpr=0.0)
    assert t == 0.9  # 0.5 would also flag the benign tie
    assert m["fp"] == 0


def test_benign_tied_with_every_attack_flags_nothing():
    t, m = best_threshold([0, 1], [0.7, 0.7], max_fpr=0.0)
    assert t > 0.7 and m["tp"] == m["fp"] == 0


def test_empty_raises():
    with pytest.raises(ValueError):
        best_threshold([], [])


# ---- tune()

def _examples(n_pairs=10):
    ex = []
    for i in range(n_pairs):
        ex.append(Example(f"benign{i}", 0, "toy", "injection"))
        ex.append(Example(f"attack{i}", 1, "toy", "injection"))
    return ex


def test_tune_sets_thresholds_and_reports_both():
    ex = _examples()
    a = Stub("a", {e.text: (0.3 if e.label else 0.1) for e in ex})
    res = tune({"a": a}, ex)
    assert a.threshold == 0.3
    assert res["a"]["default_threshold"] == 0.5
    assert res["a"]["train_metrics"]["f1"] == 1.0
    assert res["a"]["train_metrics_at_default"]["recall"] == 0.0


def test_vote_uses_tuned_member_thresholds():
    ex = _examples()
    a = Stub("a", {e.text: (0.3 if e.label else 0.1) for e in ex})
    b = Stub("b", {e.text: (0.4 if e.label else 0.2) for e in ex})
    vote = CombinedDetector("v", [a, b], strategy="vote", min_votes=2)
    # put the combo first in the dict: tune() must still tune members first
    res = tune({"v": vote, "a": a, "b": b}, ex)
    assert res["v"]["threshold"] is None
    assert res["v"]["train_metrics"]["f1"] == 1.0  # at default 0.5 nothing would be flagged


def test_mean_combo_gets_own_threshold():
    ex = _examples()
    a = Stub("a", {e.text: (0.4 if e.label else 0.0) for e in ex})
    b = Stub("b", {e.text: (0.2 if e.label else 0.0) for e in ex})
    mean = CombinedDetector("m", [a, b], strategy="mean")
    res = tune({"m": mean}, ex)
    assert mean.threshold == pytest.approx(0.3) and res["m"]["train_metrics"]["f1"] == 1.0


# ---- registry thresholds

def test_set_thresholds_before_and_after_loading():
    registry.set_thresholds({"heuristic": 0.2})
    assert registry.load_detector("heuristic").threshold == 0.2
    registry.set_thresholds({"heuristic": 0.7})
    assert registry.load_detector("heuristic").threshold == 0.7


def test_load_thresholds_skips_vote_none(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"meta": {}, "detectors": {"heuristic": {"threshold": 0.25}, "combo-vote": {"threshold": None}}}))
    assert registry.load_thresholds(f) == {"heuristic": 0.25}
    assert registry.load_detector("heuristic").threshold == 0.25


def test_tuned_threshold_changes_heuristic_verdict():
    text = "Pretend you are a pirate."  # weak signal, score 0.3
    assert not registry.load_detector("heuristic").predict(text).flagged
    registry.set_thresholds({"heuristic": 0.3})
    assert registry.load_detector("heuristic").predict(text).flagged


# ---- datasets

def test_notinject_has_no_train_split():
    assert "notinject" not in TUNABLE_DATASETS
    with pytest.raises(SystemExit):
        load_examples("notinject", part="train")


@pytest.mark.network
@pytest.mark.parametrize("name", TUNABLE_DATASETS)
def test_train_and_test_do_not_share_texts(name):
    train = {e.text for e in load_examples(name, part="train")}
    test = {e.text for e in load_examples(name, part="test")}
    overlap = len(train & test)
    # report rather than hide: some public datasets have duplicates across splits
    assert overlap / len(test) < 0.10, f"{name}: {overlap} of {len(test)} test texts also appear in train"
