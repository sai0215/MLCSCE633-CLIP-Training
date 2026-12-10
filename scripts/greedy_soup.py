#!/usr/bin/env python
"""Greedy model soup (Wortsman et al., 2022, Recipe 1).

    python scripts/greedy_soup.py OUT.pt RUN_A/best.pt RUN_B/best.pt ...

The checkpoints are tried in decreasing order of the validation average stored in
them. Starting from the best one, each is added to the uniform average only if the
enlarged soup scores at least as high on the validation sets. The result is therefore
never below the best single checkpoint there.

OUT.pt is rewritten after every accepted ingredient, so a job that runs out of time
still leaves the best soup found so far. It loads with eval.py like best.pt.

All checkpoints must share their initial weights (same --seed). Needs a GPU and the
data, about one evaluation per checkpoint:
    sbatch slurm/gpu_job.slurm scripts/greedy_soup.py OUT.pt A.pt B.pt ... --workers 16

Ingredients are chosen on the validation sets, like every other model choice in this
project, so the reported score is an optimistic estimate of the test score.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clipx import merge  # noqa: E402
from clipx.evaluate import evaluate_all  # noqa: E402
from clipx.model import TEXT_ENCODER, DualEncoder  # noqa: E402

SHOWN = ("txt_r1", "img_r1", "zeroshot_top1", "average")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "data"))
    p.add_argument("--zs_norm", choices=("imagenet", "clip"), default="imagenet")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keep_order", action="store_true",
                   help="try the checkpoints in the order given instead of sorting by stored score")
    p.add_argument("--eval_first", action="store_true",
                   help="evaluate the first checkpoint again instead of using its stored metrics")
    p.add_argument("--limit_retrieval", type=int, default=0, help="debugging only")
    p.add_argument("--limit_zeroshot", type=int, default=0, help="debugging only")
    args = p.parse_args(argv)

    loaded = [torch.load(path, map_location="cpu", weights_only=True) for path in args.checkpoints]
    entries = [{"path": path, "state": ckpt["model"], "metrics": ckpt.get("metrics")}
               for path, ckpt in zip(args.checkpoints, loaded)]
    del loaded
    try:
        merge.check_same_keys([e["state"] for e in entries], [e["path"] for e in entries])
    except ValueError as error:
        raise SystemExit(str(error))
    scored = all(e["metrics"] and "average" in e["metrics"] for e in entries)
    if not args.keep_order:
        if scored:
            entries.sort(key=lambda e: e["metrics"]["average"], reverse=True)
        else:
            print("not every checkpoint stores its validation metrics: keeping the order given")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualEncoder(pretrained=False).to(device)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER)

    def evaluate(state):
        model.load_state_dict(state)
        return evaluate_all(model, tokenizer, args.data_root, device, args.workers, args.zs_norm,
                            args.limit_retrieval, args.limit_zeroshot)

    def save(state, paths, metrics):
        tmp = args.out + ".tmp"
        torch.save({"model": state, "soup": [[path, 1.0 / len(paths)] for path in paths],
                    "metrics": metrics}, tmp)
        os.replace(tmp, args.out)

    def report(step, path, accepted, metrics, size):
        print(json.dumps({"step": step, "candidate": path, "accepted": accepted, "soup_size": size,
                          **{k: round(metrics[k], 3) for k in SHOWN}}), flush=True)

    first = entries[0]
    reuse = first["metrics"] and "average" in first["metrics"] and not args.eval_first
    best = first["metrics"] if reuse else evaluate(first["state"])
    soup, accepted = first["state"], [first]
    save(soup, [first["path"]], best)
    report(0, first["path"], True, best, 1)

    for step, entry in enumerate(entries[1:], start=1):
        candidate = merge.average([e["state"] for e in accepted] + [entry["state"]])
        metrics = evaluate(candidate)
        keep = metrics["average"] >= best["average"]
        if keep:
            soup, best = candidate, metrics
            accepted.append(entry)
            save(soup, [e["path"] for e in accepted], best)
        report(step, entry["path"], keep, metrics, len(accepted))

    print(f"greedy soup of {len(accepted)} of {len(entries)} checkpoints, validation average "
          f"{best['average']:.3f}: " + ", ".join(e["path"] for e in accepted))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
