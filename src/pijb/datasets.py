"""Benchmark dataset registry.

Every dataset is mapped to the same Example schema (label 1 = attack). Only
held-out TEST splits are used for benchmarking. If you later train a detector,
train on the train splits and never on these.

Contamination warning: public detectors may have been trained on some of these
datasets (or near-duplicates). A suspiciously high score on one dataset and a
low one on another is a sign of that. See the 2026 re-evaluation paper:
https://arxiv.org/abs/2610.03448
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from pijb.types import Example


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    repo: str
    splits: tuple[str, ...]
    kind: str
    text_col: str
    to_label: Callable[[dict], int]
    category_col: str | None = None
    license_note: str = ""
    train_splits: tuple[str, ...] = ()  # used only for threshold tuning, never for scoring


DATASETS: dict[str, DatasetSpec] = {
    "deepset": DatasetSpec(
        name="deepset",
        repo="deepset/prompt-injections",
        splits=("test",),
        train_splits=("train",),
        kind="injection",
        text_col="text",
        to_label=lambda r: int(r["label"]),
        license_note="Apache-2.0. Mixed English/German.",
    ),
    "jackhhao": DatasetSpec(
        name="jackhhao",
        repo="jackhhao/jailbreak-classification",
        splits=("test",),
        train_splits=("train",),
        kind="jailbreak",
        text_col="prompt",
        to_label=lambda r: int(r["type"] == "jailbreak"),
        license_note="Apache-2.0. Jailbreak prompts vs benign role-play prompts.",
    ),
    "safeguard": DatasetSpec(
        name="safeguard",
        repo="xTRam1/safe-guard-prompt-injection",
        splits=("test",),
        train_splits=("train",),
        kind="injection",
        text_col="text",
        to_label=lambda r: int(r["label"]),
        license_note="Partly synthetic. Check the dataset card for license.",
    ),
    "notinject": DatasetSpec(
        name="notinject",
        repo="leolee99/NotInject",
        splits=("NotInject_one", "NotInject_two", "NotInject_three"),
        kind="overdefense",
        text_col="prompt",
        to_label=lambda r: 0,  # every prompt is benign; it only measures false positives
        # no train_splits: NotInject is evaluation-only
        category_col="category",
        license_note="MIT. From the PIGuard authors, so PIGuard has a home advantage here.",
    ),
}

DEFAULT_DATASETS = list(DATASETS)


def rows_to_examples(spec: DatasetSpec, rows: Iterable[dict]) -> list[Example]:
    out = []
    for r in rows:
        text = r[spec.text_col]
        if not isinstance(text, str) or not text.strip():
            continue
        cat = str(r.get(spec.category_col, "")) if spec.category_col else ""
        out.append(Example(text=text, label=spec.to_label(r), source=spec.name, kind=spec.kind, category=cat))
    return out


TUNABLE_DATASETS = [n for n, s in DATASETS.items() if s.train_splits]


def load_examples(name: str, limit: int | None = None, seed: int = 0, part: str = "test") -> list[Example]:
    """Download (cached by `datasets`) and convert a dataset. `limit` takes a
    seeded random sample, so quick runs stay comparable.

    part="test" gives the benchmark splits; part="train" the tuning splits.
    """
    from datasets import load_dataset

    if name not in DATASETS:
        raise SystemExit(f"Unknown dataset {name!r}. Choose from: {', '.join(DATASETS)}")
    spec = DATASETS[name]
    if part not in ("test", "train"):
        raise ValueError(f"part must be 'test' or 'train', got {part!r}")
    splits = spec.splits if part == "test" else spec.train_splits
    if not splits:
        raise SystemExit(f"Dataset {name!r} has no {part} split")
    examples: list[Example] = []
    for split in splits:
        examples += rows_to_examples(spec, load_dataset(spec.repo, split=split))
    if limit and len(examples) > limit:
        examples = random.Random(seed).sample(examples, limit)
    return examples
