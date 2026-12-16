"""Command line: `pijb scan` for one prompt, `pijb bench` for the benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pijb.datasets import DATASETS, DEFAULT_DATASETS, load_examples
from pijb.detectors import DETECTORS, DEFAULT_DETECTORS, load_detector


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def cmd_scan(args) -> int:
    text = args.text if args.text is not None else sys.stdin.read()
    worst = 0.0
    for name in args.detectors:
        p = load_detector(name).predict(text)
        worst = max(worst, p.score)
        verdict = "FLAGGED" if p.flagged else "ok"
        print(f"{name:20s} {verdict:8s} score={p.score:.3f}  {', '.join(p.reasons)}")
    return 1 if worst >= 0.5 else 0


def cmd_bench(args) -> int:
    from pijb.benchmark import run_one, to_markdown, write_outputs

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

    meta = {"detectors": ",".join(args.detectors), "datasets": ",".join(args.datasets), "limit": args.limit, "seed": args.seed}
    run_dir = write_outputs(Path(args.out), results, all_rows, meta)
    print(to_markdown(results))
    print(f"wrote {run_dir}/report.md, metrics.json, predictions.csv")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pijb", description="Prompt injection / jailbreak detection")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="score one prompt (argument or stdin)")
    s.add_argument("text", nargs="?")
    s.add_argument("-d", "--detectors", type=_csv, default=["heuristic"], help=f"comma list from: {', '.join(DETECTORS)}")
    s.set_defaults(func=cmd_scan)

    b = sub.add_parser("bench", help="run the benchmark")
    b.add_argument("-d", "--detectors", type=_csv, default=DEFAULT_DETECTORS, help=f"comma list from: {', '.join(DETECTORS)}")
    b.add_argument("-s", "--datasets", type=_csv, default=DEFAULT_DATASETS, help=f"comma list from: {', '.join(DATASETS)}")
    b.add_argument("-n", "--limit", type=int, default=None, help="random sample size per dataset (for quick runs)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("-o", "--out", default="results")
    b.set_defaults(func=cmd_bench)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
