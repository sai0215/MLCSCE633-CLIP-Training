#!/usr/bin/env python
"""Blend a soup's encoders back towards the pretrained starting weights (WiSE-FT style).

    python scripts/wise_blend.py --soup S.pt --init INIT.pt --out_dir DIR \
        --alphas 0.97 0.95 0.9 0.8 --both 0.9

1. Diagnostics per part: norm(w)/norm(w0) and cos(w - w0, -w0) (weights only, no BN stats).
2. BatchNorm-aware rescale of the image encoder: every conv weight is scaled to the norm
   of its starting tensor (factor c), and the following BatchNorm's running_mean is
   multiplied by c and running_var by c^2. The network's output is unchanged (checked on
   a random batch), and afterwards alpha is the real mix between trained and starting
   weights.
3. Blends: image encoder only at each alpha (text encoder and heads untouched), and
   optionally both encoders at --both. merged = alpha * trained + (1 - alpha) * start.

Uses only our own checkpoint and the weights every seed-42 run started from (the
pretrained encoders the course prescribes and the seed-42 heads). Needs no data.
"""

import argparse
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clipx.model import DualEncoder  # noqa: E402

PARTS = ("visual_encoder.", "text_encoder.", "vision_proj.", "text_proj.")
BN_STATS = ("running_mean", "running_var")


def is_weight(key, t):
    return t.is_floating_point() and not key.endswith(BN_STATS)


def flat(state, keys):
    return torch.cat([state[k].float().flatten() for k in keys])


def diagnostics(state, init, title):
    print(f"\n{title}\n{'part':22s} {'norm(w)/norm(w0)':>16s} {'cos(w-w0,-w0)':>14s}")
    rows = [(p[:-1], [k for k in state if k.startswith(p) and is_weight(k, state[k])]) for p in PARTS]
    rows.append(("visual convs only", [k for k in state if k.startswith("visual_encoder.") and state[k].dim() == 4]))
    for name, keys in rows:
        w, w0 = flat(state, keys), flat(init, keys)
        print(f"{name:22s} {(w.norm() / w0.norm()).item():16.3f} "
              f"{F.cosine_similarity(w - w0, -w0, dim=0).item():14.3f}")


def bn_of(conv_key):
    base = conv_key[: -len(".weight")]
    m = re.match(r"(.*)conv(\d)$", base)
    if m:
        return f"{m.group(1)}bn{m.group(2)}"
    if base.endswith("downsample.0"):
        return base[:-1] + "1"
    raise KeyError(f"no BatchNorm known for {conv_key}")


def rescale(state, init):
    out = {k: v.clone() for k, v in state.items()}
    factors = []
    for k, w in state.items():
        if not (k.startswith("visual_encoder.") and w.dim() == 4):
            continue
        bn = bn_of(k)
        for s in BN_STATS:
            if f"{bn}.{s}" not in state:
                raise KeyError(f"{bn}.{s} missing")
        c = (init[k].float().norm() / w.float().norm()).item()
        factors.append(c)
        out[k] = (w.float() * c).to(w.dtype)
        out[f"{bn}.running_mean"] = state[f"{bn}.running_mean"] * c
        out[f"{bn}.running_var"] = state[f"{bn}.running_var"] * c * c
    f = torch.tensor(factors)
    print(f"\nrescaled {len(factors)} conv tensors; factor c min {f.min():.3f} median {f.median():.3f} max {f.max():.3f}")
    return out


@torch.no_grad()
def check_same_output(a, b):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualEncoder(pretrained=False).to(device).eval()
    x = torch.randn(16, 3, 224, 224, device=device, generator=torch.Generator(device).manual_seed(0))
    outs = []
    for state in (a, b):
        model.load_state_dict(state)
        outs.append((model.visual_encoder(x), model.encode_image(x)))
    feat = ((outs[0][0] - outs[1][0]).norm() / outs[0][0].norm()).item()
    emb = ((outs[0][1] - outs[1][1]).norm() / outs[0][1].norm()).item()
    print(f"rescale check on a random batch: relative change in features {feat:.2e}, in embeddings {emb:.2e}")
    if emb > 1e-2:
        raise SystemExit("rescaling changed the output: not saving blends")


def blend(trained, init, alpha, prefixes):
    out = {}
    for k, v in trained.items():
        if v.is_floating_point() and k.startswith(prefixes):
            out[k] = (alpha * v.float() + (1 - alpha) * init[k].float()).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--soup", required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.97, 0.95, 0.9, 0.8])
    p.add_argument("--both", type=float, nargs="*", default=[0.9])
    args = p.parse_args()

    state = torch.load(args.soup, map_location="cpu", weights_only=True)["model"]
    init = torch.load(args.init, map_location="cpu", weights_only=True)["model"]
    if list(state) != list(init):
        raise SystemExit("soup and init have different parameter names")

    diagnostics(state, init, "trained soup vs starting weights")
    scaled = rescale(state, init)
    diagnostics(scaled, init, "after the BatchNorm-aware rescale of the image encoder")
    check_same_output(state, scaled)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(f"wise_vis_{a}", a, ("visual_encoder.",)) for a in args.alphas]
    jobs += [(f"wise_both_{a}", a, ("visual_encoder.", "text_encoder.")) for a in args.both]
    for name, alpha, prefixes in jobs:
        path = out / f"{name}.pt"
        torch.save({"model": blend(scaled, init, alpha, prefixes),
                    "wise": {"soup": args.soup, "init": args.init, "alpha": alpha, "parts": list(prefixes)}}, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
