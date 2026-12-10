"""Add an exponential moving average (EMA) of the weights to train.py.

    --ema 0.9998            decay per step (0 = off, the default)
    --ema_start_epoch 15    start averaging at this epoch (before it, the EMA copies the weights)

The EMA model is evaluated together with the live model at every evaluation and saved
as ema.pt (with its metrics); log.jsonl gets ema_txt_r1, ema_img_r1, ema_zeroshot_top1,
ema_average. best.pt / final.pt are unchanged, so existing tools keep working. The EMA
state is stored in last.pt, so a resumed run continues it.
"""

import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "train.py")
s = path.read_text()


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"expected {count} match(es), found {n}: {old[:70]!r}")
    s = s.replace(old, new)


sub("import argparse\n", "import argparse\nimport copy\n")
sub('    init.pt         weights before the first step (only with --save_init)\n',
    '    init.pt         weights before the first step (only with --save_init)\n'
    '    ema.pt          EMA of the weights, with its metrics (only with --ema)\n')
sub('ADDED_ARGS = {"cyclip_lambda": 0.0}',
    'ADDED_ARGS = {"cyclip_lambda": 0.0, "ema": 0.0, "ema_start_epoch": 0}')
sub('    g.add_argument("--save_init", action="store_true",\n',
    '    g.add_argument("--ema", type=float, default=0.0,\n'
    '                   help="decay of an exponential moving average of the weights, updated every "\n'
    '                        "step (0 = off). Evaluated alongside the model and saved as ema.pt")\n'
    '    g.add_argument("--ema_start_epoch", type=int, default=0,\n'
    '                   help="with --ema: copy the weights until this epoch, average from then on")\n'
    '    g.add_argument("--save_init", action="store_true",\n')

# Build the EMA model after the optimizer.
sub('    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)\n',
    '    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)\n'
    '    ema_model = copy.deepcopy(model).eval() if args.ema else None\n'
    '    if ema_model is not None:\n'
    '        for p in ema_model.parameters():\n'
    '            p.requires_grad_(False)\n'
    '        ema_float = [t for t in ema_model.state_dict().values() if t.is_floating_point()]\n'
    '        live_float = [t for t in model.state_dict().values() if t.is_floating_point()]\n'
    '        ema_best = -1.0\n')

# Resume.
sub('        start_epoch, best = state["epoch"], state["best"]\n',
    '        start_epoch, best = state["epoch"], state["best"]\n'
    '        if ema_model is not None and "ema" in state:\n'
    '            ema_model.load_state_dict(state["ema"])\n'
    '            ema_best = state.get("ema_best", -1.0)\n')

# Update after each optimizer step.
sub('            scaler.step(optimizer)\n            scaler.update()\n',
    '            scaler.step(optimizer)\n            scaler.update()\n'
    '            if ema_model is not None:\n'
    '                with torch.no_grad():\n'
    '                    decay = args.ema if epoch >= args.ema_start_epoch else 0.0\n'
    '                    torch._foreach_mul_(ema_float, decay)\n'
    '                    torch._foreach_add_(ema_float, live_float, alpha=1.0 - decay)\n'
    '                    for name, buf in model.named_buffers():\n'
    '                        if not buf.is_floating_point():\n'
    '                            ema_model.get_buffer(name).copy_(buf)\n')

# Evaluate and save the EMA.
sub('                save_atomic({"model": model.state_dict(), "epoch": epoch + 1, "metrics": metrics}, out / "best.pt")\n',
    '                save_atomic({"model": model.state_dict(), "epoch": epoch + 1, "metrics": metrics}, out / "best.pt")\n'
    '            if ema_model is not None:\n'
    '                ema_metrics = evaluate_all(ema_model, tokenizer, args.data_root, device, args.workers,\n'
    '                                           args.zs_norm, args.limit_retrieval, args.limit_zeroshot)\n'
    '                record.update({f"ema_{k}": v for k, v in ema_metrics.items()})\n'
    '                if ema_metrics["average"] > ema_best:\n'
    '                    ema_best = ema_metrics["average"]\n'
    '                    save_atomic({"model": ema_model.state_dict(), "epoch": epoch + 1, "metrics": ema_metrics,\n'
    '                                 "ema": args.ema, "ema_start_epoch": args.ema_start_epoch}, out / "ema.pt")\n')

# Keep the EMA in last.pt.
sub('                     "epoch": epoch + 1, "best": best}, last)\n',
    '                     "epoch": epoch + 1, "best": best,\n'
    '                     **({"ema": ema_model.state_dict(), "ema_best": ema_best} if ema_model is not None else {})},\n'
    '                    last)\n')

path.write_text(s)
print("patched", path)
