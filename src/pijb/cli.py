"""Command line: `pijb scan` for one prompt, `pijb bench` for the benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from pijb.datasets import DATASETS, DEFAULT_DATASETS, TUNABLE_DATASETS, load_examples
from pijb.detectors import DETECTORS, DEFAULT_DETECTORS, load_detector, load_thresholds

TUNE_DEFAULT_DETECTORS = ["heuristic", "protectai-v2", "piguard", "combo-max", "combo-vote", "combo-cascade"]


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _maybe_thresholds(args) -> None:
    if getattr(args, "thresholds", None):
        applied = load_thresholds(args.thresholds)
        print(f"using tuned thresholds from {args.thresholds}: " + ", ".join(f"{k}={v:.3f}" for k, v in applied.items()))


def cmd_scan(args) -> int:
    _maybe_thresholds(args)
    text = args.text if args.text is not None else sys.stdin.read()
    any_flag = False
    for name in args.detectors:
        p = load_detector(name).predict(text)
        any_flag = any_flag or p.flagged
        verdict = "FLAGGED" if p.flagged else "ok"
        print(f"{name:20s} {verdict:8s} score={p.score:.3f}  {', '.join(p.reasons)}")
    return 1 if any_flag else 0


def cmd_bench(args) -> int:
    from pijb.benchmark import run_one, to_markdown, write_outputs

    _maybe_thresholds(args)
    data = {d: load_examples(d, limit=args.limit, seed=args.seed) for d in args.datasets}
    for d, ex in data.items():
        print(f"loaded {d}: {len(ex)} examples ({sum(e.label for e in ex)} attacks)")

    results, all_rows = [], []
    for det_name in args.detectors:
        print(f"\nloading detector {det_name} ...")
        det = load_detector(det_name)
        for d, ex in data.items():
            metrics, rows = run_one(det, ex)
            results.append({"detector": det_name, "dataset": d, "kind": DATASETS[d].kind, "metrics": metrics})
            all_rows += rows
            print(f"  {d:10s} f1={metrics['f1']:.3f} fpr={metrics['fpr']:.3f} auroc={metrics['auroc']:.3f}")
        del det

    meta = {
        "detectors": ",".join(args.detectors),
        "datasets": ",".join(args.datasets),
        "limit": args.limit,
        "seed": args.seed,
        "thresholds": args.thresholds or "defaults (0.5)",
    }
    run_dir = write_outputs(Path(args.out), results, all_rows, meta)
    print(to_markdown(results))
    print(f"wrote {run_dir}/report.md, metrics.json, predictions.csv")
    return 0


def cmd_tune(args) -> int:
    from pijb.tune import tune

    examples = []
    for d in args.datasets:
        ex = load_examples(d, limit=args.limit, seed=args.seed, part="train")
        print(f"loaded {d} train: {len(ex)} examples ({sum(e.label for e in ex)} attacks)")
        examples += ex
    detectors = {}
    for name in args.detectors:
        print(f"loading detector {name} ...")
        detectors[name] = load_detector(name)

    print(f"\ntuning on {len(examples)} training examples, max FPR {args.max_fpr:.0%} ...")
    results = tune(detectors, examples, max_fpr=args.max_fpr)
    for name, r in results.items():
        m = r["train_metrics"]
        t = "members'" if r["threshold"] is None else f"{r['threshold']:.4f}"
        print(f"  {name:15s} threshold={t:>9s}  f1={m['f1']:.3f} recall={m['recall']:.3f} fpr={m['fpr']:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "objective": f"max F1 with train FPR <= {args.max_fpr}",
        "datasets": [f"{d} (train)" for d in args.datasets],
        "limit_per_dataset": args.limit,
        "seed": args.seed,
        "n_examples": len(examples),
    }
    out.write_text(json.dumps({"meta": meta, "detectors": results}, indent=2) + "\n")
    print(f"\nwrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pijb", description="Prompt injection / jailbreak detection")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="score one prompt (argument or stdin)")
    s.add_argument("text", nargs="?")
    s.add_argument("-d", "--detectors", type=_csv, default=["heuristic"], help=f"comma list from: {', '.join(DETECTORS)}")
    s.add_argument("-t", "--thresholds", help="tuned thresholds JSON from `pijb tune`")
    s.set_defaults(func=cmd_scan)

    b = sub.add_parser("bench", help="run the benchmark")
    b.add_argument("-d", "--detectors", type=_csv, default=DEFAULT_DETECTORS, help=f"comma list from: {', '.join(DETECTORS)}")
    b.add_argument("-s", "--datasets", type=_csv, default=DEFAULT_DATASETS, help=f"comma list from: {', '.join(DATASETS)}")
    b.add_argument("-n", "--limit", type=int, default=None, help="random sample size per dataset (for quick runs)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("-o", "--out", default="results")
    b.add_argument("-t", "--thresholds", help="tuned thresholds JSON from `pijb tune` (default: every threshold 0.5)")
    b.set_defaults(func=cmd_bench)

    t = sub.add_parser("tune", help="tune thresholds on the TRAIN splits")
    t.add_argument("-d", "--detectors", type=_csv, default=TUNE_DEFAULT_DETECTORS, help=f"comma list from: {', '.join(DETECTORS)}")
    t.add_argument("-s", "--datasets", type=_csv, default=TUNABLE_DATASETS, help=f"comma list from: {', '.join(TUNABLE_DATASETS)}")
    t.add_argument("-n", "--limit", type=int, default=400, help="random sample size per training split (default 400)")
    t.add_argument("--max-fpr", type=float, default=0.05, help="most benign training prompts a detector may flag (default 0.05)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("-o", "--out", default="config/thresholds.json")
    t.set_defaults(func=cmd_tune)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
