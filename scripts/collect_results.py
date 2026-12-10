#!/usr/bin/env python
"""Summarise all runs as a Markdown or LaTeX table (standard library only).

    python scripts/collect_results.py $SCRATCH/clip_project/runs
    python scripts/collect_results.py <runs_dir> --latex
    python scripts/collect_results.py <runs_dir> --full     # R@5, R@10, top-5, final tau

Each row reports the evaluated epoch with the highest validation average, which
is the epoch saved as best.pt.
"""

import argparse
import json
from pathlib import Path

COLUMNS = [("txt_r1", "COCO I2T R@1"), ("img_r1", "COCO T2I R@1"),
           ("zeroshot_top1", "ImageNet Top-1"), ("average", "Average")]
FULL_COLUMNS = [("txt_r1", "I2T R@1"), ("txt_r5", "I2T R@5"), ("txt_r10", "I2T R@10"),
                ("img_r1", "T2I R@1"), ("img_r5", "T2I R@5"), ("img_r10", "T2I R@10"),
                ("zeroshot_top1", "IN Top-1"), ("zeroshot_top5", "IN Top-5"), ("average", "Average")]


def final_tau(record):
    """Temperature at the last epoch: img / txt means for isogclr, '-' for siglip."""
    if "tau_img" in record:
        return f"{record['tau_img']:.3f} / {record['tau_txt']:.3f}"
    if "tau" in record:
        return f"{record['tau']:.3f}"
    return "-"


def read_run(run_dir):
    log = run_dir / "log.jsonl"
    if not log.exists():
        return None
    # A job killed between logging and checkpointing repeats an epoch; keep the latest.
    records = {}
    for line in log.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        records[record["epoch"]] = record
    evaluated = [r for r in records.values() if "average" in r]
    if not evaluated:
        return None
    config = json.loads((run_dir / "config.json").read_text())
    best = max(evaluated, key=lambda r: r["average"])
    # 30 and 128 must match EPOCHS and BATCH_SIZE in train.py (this script avoids importing torch).
    debug = config["epochs"] != 30 or config["batch_size"] != 128 or any(
        config[k] for k in ("limit_train", "limit_retrieval", "limit_zeroshot"))
    # best comes first: its "loss" (mean training loss) must not replace the loss name.
    return {**best, "name": run_dir.name, "loss": config["loss"], "optimizer": config["optimizer"],
            "best_epoch": best["epoch"], "epochs_done": max(records), "debug": debug,
            "final_tau": final_tau(records[max(records)])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_dir", type=Path)
    p.add_argument("--latex", action="store_true")
    p.add_argument("--include_debug", action="store_true", help="also list smoke tests")
    p.add_argument("--full", action="store_true", help="all recalls, ImageNet top-5 and final tau")
    args = p.parse_args()

    rows = [r for d in sorted(args.runs_dir.iterdir()) if d.is_dir() and (r := read_run(d))]
    rows = [r for r in rows if args.include_debug or not r["debug"]]
    if not rows:
        raise SystemExit("no evaluated runs found")
    rows.sort(key=lambda r: r["average"], reverse=True)

    columns = FULL_COLUMNS if args.full else COLUMNS
    header = ["Run", "Loss", "Optimizer", "Best / done"] + [title for _, title in columns]
    table = [[r["name"], r["loss"], r["optimizer"], f"{r['best_epoch']} / {r['epochs_done']}"]
             + [f"{r[key]:.2f}" for key, _ in columns] for r in rows]
    if args.full:
        header.append("Final tau")
        for row, r in zip(table, rows):
            row.append(r["final_tau"])
    if args.latex:
        print("\\begin{tabular}{llll" + "r" * (len(header) - 4) + "}\n\\hline")
        print(" & ".join(header) + " \\\\\n\\hline")
        for row in table:
            print(" & ".join(str(cell).replace("_", "\\_") for cell in row) + " \\\\")
        print("\\hline\n\\end{tabular}")
    else:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in table:
            print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    main()
