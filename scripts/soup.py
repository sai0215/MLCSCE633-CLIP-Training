#!/usr/bin/env python
"""Average the weights of checkpoints that share an initialisation (a model soup).

    python scripts/soup.py OUT.pt A.pt:0.5 B.pt:0.5

Weights are normalised to sum to 1. Integer buffers (BatchNorm num_batches_tracked)
are copied from the first checkpoint. The output loads with eval.py like best.pt.
"""
import sys

import torch


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out, specs = sys.argv[1], sys.argv[2:]
    paths, weights = [], []
    for spec in specs:
        path, _, w = spec.rpartition(":")
        if not path:
            path, w = spec, "1"
        paths.append(path)
        weights.append(float(w))
    total = sum(weights)
    weights = [w / total for w in weights]

    states = [torch.load(p, map_location="cpu", weights_only=True)["model"] for p in paths]
    keys = list(states[0].keys())
    for p, s in zip(paths[1:], states[1:]):
        if list(s.keys()) != keys:
            raise SystemExit(f"{p} has different parameter names: not the same model")

    soup = {}
    for k in keys:
        t0 = states[0][k]
        if t0.is_floating_point():
            soup[k] = sum(w * s[k].float() for w, s in zip(weights, states)).to(t0.dtype)
        else:
            soup[k] = t0.clone()
    torch.save({"model": soup, "soup": [[p, w] for p, w in zip(paths, weights)]}, out)
    print("wrote", out, "from", ", ".join(f"{p} x {w:.3f}" for p, w in zip(paths, weights)))


if __name__ == "__main__":
    main()
