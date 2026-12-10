#!/usr/bin/env python
"""Soup with learned mixing weights (Wortsman et al., 2022, "learned soup"), found by
coordinate search on the validation sets.

    python scripts/learned_soup.py OUT.pt A.pt B.pt C.pt ... --workers 16

Starts from equal weights. In each pass, every ingredient's weight is multiplied in turn
by each factor in --factors (0 removes it), the weights are renormalised, and a change is
kept only if the validation average rises by at least --min_gain. A second pass runs
only if the first one changed something. OUT.pt always holds the best soup so far and
loads with eval.py like best.pt.

All checkpoints must share their initial weights (same --seed). The weights are chosen on
the validation sets, like the greedy soup, so the score is an optimistic estimate.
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--factors", type=float, nargs="+", default=[0.0, 0.5, 2.0])
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--min_gain", type=float, default=0.0)
    p.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "data"))
    p.add_argument("--zs_norm", choices=("imagenet", "clip"), default="imagenet")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    states = [torch.load(c, map_location="cpu", weights_only=True)["model"] for c in args.checkpoints]
    merge.check_same_keys(states, args.checkpoints)
    names = [Path(c).parent.name for c in args.checkpoints]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualEncoder(pretrained=False).to(device)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER)

    def evaluate(weights):
        model.load_state_dict(merge.average(states, weights))
        return evaluate_all(model, tokenizer, args.data_root, device, args.workers, args.zs_norm)

    def show(tag, weights, metrics, kept):
        total = sum(weights)
        print(json.dumps({"try": tag, "kept": kept,
                          "weights": {n: round(w / total, 3) for n, w in zip(names, weights) if w > 0},
                          **{k: round(metrics[k], 3) for k in SHOWN}}), flush=True)

    def save(weights, metrics):
        total = sum(weights)
        tmp = args.out + ".tmp"
        torch.save({"model": merge.average(states, weights),
                    "soup": [[c, w / total] for c, w in zip(args.checkpoints, weights) if w > 0],
                    "metrics": metrics}, tmp)
        os.replace(tmp, args.out)

    weights = [1.0] * len(states)
    best = evaluate(weights)
    save(weights, best)
    show("uniform", weights, best, True)

    for n_pass in range(args.passes):
        changed = False
        for i in range(len(weights)):
            if weights[i] == 0:
                continue
            for f in args.factors:
                trial = list(weights)
                trial[i] *= f
                if sum(trial) == 0 or sum(w > 0 for w in trial) == 0:
                    continue
                metrics = evaluate(trial)
                kept = metrics["average"] >= best["average"] + args.min_gain and metrics["average"] > best["average"]
                show(f"pass {n_pass + 1}: {names[i]} x{f}", trial, metrics, kept)
                if kept:
                    weights, best, changed = trial, metrics, True
                    save(weights, best)
                    break
        if not changed:
            break

    total = sum(weights)
    print(f"learned soup: validation average {best['average']:.3f}; weights "
          + ", ".join(f"{n} {w / total:.3f}" for n, w in zip(names, weights) if w > 0))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
