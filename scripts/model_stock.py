#!/usr/bin/env python
"""Model Stock merge (Jang et al., 2024) of runs that share their initial weights.

    python scripts/model_stock.py OUT.pt --init RUN/init.pt A.pt B.pt [C.pt ...]

init.pt holds the weights before the first training step; a run started with
--save_init writes it, and it is the same for every run with that --seed. The
checkpoints should be runs that started from it and saw the data in a different order
(different --data_seed). The merge is their average, pulled back towards the initial
weights where the runs disagree; see clipx/merge.py for the formula.

Also prints how similar the runs are. cos is the cosine between the runs' changes from
the initial weights: near 1 means they are nearly the same run and averaging them gains
little; lower means they are independent, which is what a soup needs. t is how much of
the average is kept (1 = plain average, 0 = initial weights).

Needs no GPU and no data. The output loads with eval.py like best.pt. It uses only
checkpoints of our own 30-epoch runs and the weights they all started from.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clipx import merge  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--init", required=True, help="init.pt of a run with the same --seed")
    args = p.parse_args(argv)
    if len(args.checkpoints) < 2:
        p.error("give at least two checkpoints")

    init = torch.load(args.init, map_location="cpu", weights_only=True)["model"]
    states = [torch.load(path, map_location="cpu", weights_only=True)["model"] for path in args.checkpoints]
    try:
        merge.check_same_keys(states, args.checkpoints)
        merged, rows = merge.model_stock(states, init)
    except ValueError as error:
        raise SystemExit(str(error))

    print(f"{'part':<16}{'cos':>8}{'t':>8}{'weights':>14}")
    for name, row in merge.summarise(rows).items():
        print(f"{name:<16}{row['cos']:>8.3f}{row['t']:>8.3f}{row['size']:>14,}")
    torch.save({"model": merged,
                "model_stock": {"init": args.init, "checkpoints": list(args.checkpoints)}}, args.out)
    print("wrote", args.out, "from", ", ".join(args.checkpoints))


if __name__ == "__main__":
    main()
