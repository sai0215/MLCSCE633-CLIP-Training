#!/usr/bin/env python
"""Greedy soup per module: the image side and the text side pick their ingredients separately.

    python scripts/module_soup.py OUT.pt BASE_SOUP.pt CAND1.pt CAND2.pt ... --workers 16

BASE_SOUP.pt is a soup written by greedy_soup.py (it lists its ingredients and stores its
validation metrics). The network is split into two groups:
    vision = visual_encoder + vision_proj      text = text_encoder + text_proj
Each group starts with the base soup's ingredients. Each candidate is tried, in the order
given, first in the vision group, then in the text group: it joins a group's uniform
average only if the validation average of the whole model does not drop. So an
ImageNet specialist can enter only the image side, a retrieval specialist only the text
side, or both. OUT.pt always holds the best model so far and loads with eval.py.

All checkpoints must share their initial weights (same --seed). Ingredients are chosen on
the validation sets, so the score is an optimistic estimate of the test score.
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

GROUPS = {"vision": ("visual_encoder.", "vision_proj."), "text": ("text_encoder.", "text_proj.")}
SHOWN = ("txt_r1", "img_r1", "zeroshot_top1", "average")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("base")
    p.add_argument("candidates", nargs="+")
    p.add_argument("--groups", nargs="+", default=["vision", "text"], choices=list(GROUPS))
    p.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "data"))
    p.add_argument("--zs_norm", choices=("imagenet", "clip"), default="imagenet")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    base = torch.load(args.base, map_location="cpu", weights_only=True)
    base_paths = [path for path, _ in base["soup"]]
    best = base["metrics"]
    cache = {}

    def state(path):
        if path not in cache:
            cache[path] = torch.load(path, map_location="cpu", weights_only=True)["model"]
        return cache[path]

    keys = list(state(base_paths[0]).keys())
    for path in base_paths[1:] + args.candidates:
        merge.check_same_keys([state(base_paths[0]), state(path)], [base_paths[0], path])

    def build(members):
        out = {}
        for group, prefixes in GROUPS.items():
            avg = merge.average([state(path) for path in members[group]])
            out.update({k: v for k, v in avg.items() if k.startswith(prefixes)})
        rest = state(members["vision"][0])
        out.update({k: rest[k].clone() for k in keys if k not in out})
        return {k: out[k] for k in keys}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualEncoder(pretrained=False).to(device)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER)

    def evaluate(sd):
        model.load_state_dict(sd)
        return evaluate_all(model, tokenizer, args.data_root, device, args.workers, args.zs_norm)

    def save(members, metrics):
        tmp = args.out + ".tmp"
        torch.save({"model": build(members), "metrics": metrics,
                    "module_soup": {g: members[g] for g in GROUPS}}, tmp)
        os.replace(tmp, args.out)

    members = {g: list(base_paths) for g in GROUPS}
    print(json.dumps({"start": args.base, "ingredients": len(base_paths),
                      **{k: round(best[k], 3) for k in SHOWN}}), flush=True)
    step = 0
    for cand in args.candidates:
        for group in args.groups:
            trial = {g: list(v) for g, v in members.items()}
            trial[group].append(cand)
            metrics = evaluate(build(trial))
            keep = metrics["average"] >= best["average"]
            step += 1
            print(json.dumps({"step": step, "candidate": cand, "group": group, "accepted": keep,
                              "sizes": {g: len(trial[g] if keep else members[g]) for g in GROUPS},
                              **{k: round(metrics[k], 3) for k in SHOWN}}), flush=True)
            if keep:
                members, best = trial, metrics
                save(members, best)

    print(f"module soup: validation average {best['average']:.3f}; vision {len(members['vision'])} "
          f"ingredients, text {len(members['text'])} ingredients")
    print("wrote", args.out if os.path.exists(args.out) else "(nothing better than the base)")


if __name__ == "__main__":
    main()
