"""Weight-space merging of checkpoints that share their initial weights.

    average       weighted average of the weights (a model soup; Wortsman et al., 2022)
    model_stock   the average pulled back towards the shared initial weights, tensor by
                  tensor (Model Stock; Jang et al., 2024)

Both take and return plain state_dicts. Integer tensors (BatchNorm's batch counters)
are copied from the first checkpoint.
"""

import itertools

BN_STATISTICS = ("running_mean", "running_var")
GROUPS = ("visual_encoder.", "text_encoder.", "vision_proj.", "text_proj.")


def check_same_keys(states, names=None):
    keys = list(states[0].keys())
    for i, state in enumerate(states[1:], start=1):
        if list(state.keys()) != keys:
            raise ValueError(f"{names[i] if names else f'checkpoint {i}'} has different parameter names: "
                             "not the same model")
    return keys


def average(states, weights=None):
    """Weighted average of the floating-point tensors; weights are normalised to sum to 1."""
    weights = [1.0] * len(states) if weights is None else list(weights)
    total = sum(weights)
    weights = [w / total for w in weights]
    merged = {}
    for key in check_same_keys(states):
        first = states[0][key]
        if first.is_floating_point():
            merged[key] = sum(w * s[key].float() for w, s in zip(weights, states)).to(first.dtype)
        else:
            merged[key] = first.clone()
    return merged


def model_stock(states, init):
    """Returns (merged state_dict, one report row per merged weight tensor).

    For a weight tensor, let d_i = w_i - w_0 be how far run i moved from the shared
    initial weights w_0, and cos the mean cosine between the d_i of every pair of runs.
    Then
        t = N cos / (1 + (N - 1) cos),      merged = t * mean_i(w_i) + (1 - t) * w_0.
    Where the runs moved the same way (cos near 1) this is their plain average; the less
    they agree, the more of their movement is treated as noise and the further the
    result is pulled back towards w_0. cos is clipped to [0, 1].

    BatchNorm running means and variances are statistics of the activations, not
    weights, so they are averaged without the pull.
    """
    n = len(states)
    if n < 2:
        raise ValueError("Model Stock needs at least two fine-tuned checkpoints")
    keys = check_same_keys(states)
    if list(init.keys()) != keys:
        raise ValueError("the initial weights have different parameter names: not the same model")

    merged, rows = {}, []
    for key in keys:
        first = states[0][key]
        if not first.is_floating_point():
            merged[key] = first.clone()
            continue
        mean = sum(s[key].float() for s in states) / n
        if key.endswith(BN_STATISTICS):
            merged[key] = mean.to(first.dtype)
            continue
        w0 = init[key].float()
        deltas = [(s[key].float() - w0).flatten() for s in states]
        norms = [d.norm().item() for d in deltas]
        dots = {(i, j): (deltas[i] @ deltas[j]).item() for i, j in itertools.combinations(range(n), 2)}
        cosines = [dot / (norms[i] * norms[j]) for (i, j), dot in dots.items() if norms[i] > 0 and norms[j] > 0]
        # A tensor that no run changed has no direction: keep it (t = 1 returns w_0 itself).
        cos = min(1.0, max(0.0, sum(cosines) / len(cosines))) if cosines else 1.0
        t = n * cos / (1.0 + (n - 1) * cos)
        merged[key] = (t * mean + (1.0 - t) * w0).to(first.dtype)
        rows.append({"key": key, "cos": cos, "t": t, "size": first.numel(), "norms": norms, "dots": dots})
    return merged, rows


def summarise(rows):
    """Per part of the model: the cosine between whole runs, the mean t, and the size.

    The cosine is computed on all of the part's weights joined into one vector and
    averaged over pairs of runs; t is averaged over weights.
    """
    summary = {}
    for prefix in GROUPS + ("",):
        part = [r for r in rows if r["key"].startswith(prefix)]
        if not part:
            continue
        n = len(part[0]["norms"])
        squared = [sum(r["norms"][i] ** 2 for r in part) for i in range(n)]
        cosines = []
        for i, j in itertools.combinations(range(n), 2):
            if squared[i] > 0 and squared[j] > 0:
                cosines.append(sum(r["dots"][(i, j)] for r in part) / (squared[i] * squared[j]) ** 0.5)
        size = sum(r["size"] for r in part)
        summary[prefix.rstrip(".") or "all weights"] = {
            "cos": sum(cosines) / len(cosines) if cosines else float("nan"),
            "t": sum(r["t"] * r["size"] for r in part) / size,
            "size": size,
        }
    return summary
