#!/usr/bin/env python
"""Evaluate a checkpoint on the MSCOCO and ImageNet validation sets."""

import argparse
import json
import os

import torch
from transformers import AutoTokenizer

from clipx.evaluate import evaluate_all
from clipx.model import TEXT_ENCODER, DualEncoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "data"))
    p.add_argument("--zs_norm", choices=("imagenet", "clip"), default="imagenet")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit_retrieval", type=int, default=0, help="debugging only")
    p.add_argument("--limit_zeroshot", type=int, default=0, help="debugging only")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualEncoder(pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER)

    results = evaluate_all(model, tokenizer, args.data_root, device, args.workers, args.zs_norm,
                           args.limit_retrieval, args.limit_zeroshot)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
