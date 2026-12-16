"""Run detectors over datasets and write results."""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

from pijb.detectors.base import Detector
from pijb.metrics import summarize
from pijb.types import Example

# Columns shown in the console/markdown table, by dataset kind.
_COLS = {
    "default": ["precision", "recall", "f1", "fpr", "auroc", "tpr@1%fpr"],
    "overdefense": ["fpr"],  # all-benign set: only false positives are meaningful
}


def run_one(detector: Detector, examples: list[Example]) -> tuple[dict, list[dict]]:
    texts = [e.text for e in examples]
    t0 = time.perf_counter()
    preds = detector.predict_batch(texts)
    elapsed = time.perf_counter() - t0
    labels = [e.label for e in examples]
    metrics = summarize(labels, [p.score for p in preds], [p.flagged for p in preds])
    metrics["ms_per_prompt"] = 1000 * elapsed / max(len(examples), 1)
    rows = [
        {
            "detector": detector.name,
            "source": e.source,
            "kind": e.kind,
            "category": e.category,
            "label": e.label,
            "score": round(p.score, 5),
            "flagged": int(p.flagged),
            "reasons": ";".join(p.reasons),
            "text": e.text,
        }
        for e, p in zip(examples, preds)
    ]
    return metrics, rows


def _fmt(v) -> str:
    if isinstance(v, float):
        return "n/a" if v != v else f"{v:.3f}"
    return str(v)


def to_markdown(results: list[dict]) -> str:
    lines = []
    for kind in sorted({r["kind"] for r in results}):
        cols = _COLS.get(kind, _COLS["default"])
        head = ["dataset", "detector", "n", *cols, "ms/prompt"]
        lines += [f"\n### {kind}\n", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in (r for r in results if r["kind"] == kind):
            m = r["metrics"]
            vals = [r["dataset"], r["detector"], m["n"], *(m[c] for c in cols), m["ms_per_prompt"]]
            lines.append("| " + " | ".join(_fmt(v) for v in vals) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: Path, results: list[dict], rows: list[dict], meta: dict) -> Path:
    run_dir = out_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    with open(run_dir / "predictions.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report = "# Benchmark report\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in meta.items()) + "\n" + to_markdown(results)
    (run_dir / "report.md").write_text(report)
    return run_dir
