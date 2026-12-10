#!/usr/bin/env python
"""Train the dual encoder on the CC3M 100k subset.

Re-running the same command resumes from <output_dir>/last.pt, so a job that hits
its time limit only needs to be resubmitted.

Outputs in <output_dir>:
    config.json     arguments of the run
    log.jsonl       one line per epoch (training stats and, when run, metrics)
    best.pt         weights with the best validation average (submit this one)
    final.pt        weights after the last epoch
    last.pt         full training state for resuming (deleted when training ends)
    init.pt         weights before the first step (only with --save_init)
    ema.pt          EMA of the weights, with its metrics (only with --ema)
"""

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from transformers import AutoTokenizer

from clipx import losses, optim
from clipx.data import CaptionTrainDataset, tokenize
from clipx.evaluate import amp_context, evaluate_all
from clipx.model import TEXT_ENCODER, DualEncoder

# Fixed by the project rules.
BATCH_SIZE = 128
EPOCHS = 30

# Settings that may differ between the original launch and a resumed one.
RUNTIME_ARGS = {"data_root", "workers", "output_dir", "log_every", "stop_after_epoch", "save_init"}

# Arguments added after the first runs whose default is not None. A config.json saved
# before then lacks them, which means the default.
ADDED_ARGS = {"cyclip_lambda": 0.0, "ema": 0.0, "ema_start_epoch": 0, "freeze_bn": False, "freeze_stages": 0}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "data"))
    p.add_argument("--output_dir", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42,
                   help="initial weights of the projection heads, and the data order unless "
                        "--data_seed is given")
    p.add_argument("--data_seed", type=int, default=None,
                   help="batch order, augmentation and dropout (default: --seed). Runs with the "
                        "same --seed and different --data_seed start from the same weights, so "
                        "their checkpoints can be averaged")

    g = p.add_argument_group("loss")
    g.add_argument("--loss", choices=losses.LOSSES, default="sogclr")
    g.add_argument("--tau", type=float, default=0.01, help="temperature (initial value if learned)")
    g.add_argument("--learnable_tau", action="store_true", help="clip only")
    g.add_argument("--tau_final", type=float, default=None,
                   help="dcl/sogclr only: cosine-anneal tau from --tau to this value")
    g.add_argument("--gamma", type=float, default=0.8, help="sogclr/isogclr moving-average weight")
    g.add_argument("--gamma_min", type=float, default=None,
                   help="sogclr/isogclr: FastCLIP's schedule. gamma follows a cosine from 1 down to "
                        "this value over --gamma_decay_epochs and stays there; --gamma is ignored")
    g.add_argument("--gamma_decay_epochs", type=int, default=None,
                   help="with --gamma_min (default: half of the epochs)")
    g.add_argument("--cyclip_lambda", type=float, default=0.0,
                   help="weight of CyCLIP's two cyclic-consistency terms, added to any loss. The "
                        "sogclr/isogclr surrogate is about 2*tau times the CLIP loss, so the "
                        "paper's 0.25 corresponds to about 0.01 here")
    g.add_argument("--rho", type=float, default=2.0, help="isogclr")
    g.add_argument("--eta_tau", type=float, default=1e-4, help="isogclr temperature step size")
    g.add_argument("--tau_min", type=float, default=0.005, help="isogclr")
    g.add_argument("--tau_max", type=float, default=0.05, help="isogclr")

    g = p.add_argument_group("optimisation")
    g.add_argument("--optimizer", choices=tuple(optim.DEFAULTS), default="adamw")
    g.add_argument("--lr", type=float, default=None, help="default depends on the optimizer")
    g.add_argument("--weight_decay", type=float, default=None, help="default depends on the optimizer")
    g.add_argument("--backbone_lr_mult", type=float, default=1.0,
                   help="lr multiplier for the two pretrained encoders")
    g.add_argument("--vision_lr_mult", type=float, default=None,
                   help="lr multiplier for the image encoder alone (default: --backbone_lr_mult)")
    g.add_argument("--text_lr_mult", type=float, default=None,
                   help="lr multiplier for the text encoder alone (default: --backbone_lr_mult)")
    g.add_argument("--warmup_steps", type=int, default=500)
    g.add_argument("--min_lr_ratio", type=float, default=0.005)
    g.add_argument("--augment", choices=("randaug", "basic"), default="randaug")
    g.add_argument("--freeze_bn", action="store_true",
                   help="keep the image encoder's BatchNorm layers in eval mode: running statistics stay "
                        "the pretrained ImageNet ones (scale and shift still train)")
    g.add_argument("--freeze_stages", type=int, default=0,
                   help="freeze ResNet stages: 1 = stem, 2 = stem + layer1, "
                        "3 = stem + layer1 + layer2")

    g = p.add_argument_group("evaluation and logging")
    g.add_argument("--eval_every", type=int, default=5, help="0 disables evaluation")
    g.add_argument("--zs_norm", choices=("imagenet", "clip"), default="imagenet")
    g.add_argument("--log_every", type=int, default=50)
    g.add_argument("--ema", type=float, default=0.0,
                   help="decay of an exponential moving average of the weights, updated every "
                        "step (0 = off). Evaluated alongside the model and saved as ema.pt")
    g.add_argument("--ema_start_epoch", type=int, default=0,
                   help="with --ema: copy the weights until this epoch, average from then on")
    g.add_argument("--save_init", action="store_true",
                   help="also save the weights before the first step as init.pt, the anchor that "
                        "scripts/model_stock.py needs (the same for every run with this --seed)")

    g = p.add_argument_group("debugging only; any non-default value makes the run invalid for submission")
    g.add_argument("--epochs", type=int, default=EPOCHS)
    g.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    g.add_argument("--limit_train", type=int, default=0)
    g.add_argument("--limit_retrieval", type=int, default=0)
    g.add_argument("--limit_zeroshot", type=int, default=0)
    g.add_argument("--stop_after_epoch", type=int, default=0, help="exit early to test resuming")

    args = p.parse_args(argv)
    defaults = optim.DEFAULTS[args.optimizer]
    if args.lr is None:
        args.lr = defaults["lr"]
    if args.weight_decay is None:
        args.weight_decay = defaults["weight_decay"]
    if args.tau_final is not None and args.loss not in ("dcl", "sogclr"):
        p.error("--tau_final only applies to --loss dcl or sogclr")
    if args.learnable_tau and args.loss != "clip":
        p.error("--learnable_tau only applies to --loss clip")
    if args.gamma_min is not None:
        if args.loss not in ("sogclr", "isogclr"):
            p.error("--gamma_min only applies to --loss sogclr or isogclr")
        if not 0.0 < args.gamma_min <= 1.0:
            p.error("--gamma_min must be in (0, 1]")
    if args.gamma_decay_epochs is not None and (args.gamma_min is None or args.gamma_decay_epochs < 1):
        p.error("--gamma_decay_epochs needs --gamma_min and must be at least 1")
    if args.cyclip_lambda < 0:
        p.error("--cyclip_lambda must not be negative")
    return args


class EpochSampler(Sampler):
    """Shuffle that depends only on (seed, epoch), so resumed runs see the same batches."""

    def __init__(self, size, seed):
        self.size, self.seed, self.epoch = size, seed, 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        return iter(torch.randperm(self.size, generator=generator).tolist())

    def __len__(self):
        return self.size


def save_atomic(obj, path):
    """Write to a temp file then rename, so a job killed mid-save never leaves a corrupt checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def check_config(args, path):
    current = {k: v for k, v in vars(args).items() if k not in RUNTIME_ARGS}
    if path.exists():
        saved = json.loads(path.read_text())
        saved = {k: saved.get(k, ADDED_ARGS.get(k)) for k in current}
        changed = {k: (saved[k], v) for k, v in current.items() if saved[k] != v}
        if changed:
            raise SystemExit(f"{path.parent} was started with different settings (saved, new): {changed}\n"
                             "Use a new --output_dir.")
    else:
        path.write_text(json.dumps(current, indent=2))


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    check_config(args, out / "config.json")
    if (out / "final.pt").exists():
        print(f"{out} already finished (final.pt exists).")
        return
    if args.epochs != EPOCHS or args.batch_size != BATCH_SIZE or args.limit_train:
        print("WARNING: debug settings in use; this run does not follow the project rules.")

    # --seed fixes the initial weights (the projection heads are drawn below, when the
    # model is built). data_seed fixes what the run sees: batch order, augmentation, dropout.
    data_seed = args.seed if args.data_seed is None else args.data_seed
    gamma_decay = args.gamma_decay_epochs or max(1, args.epochs // 2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    dataset = CaptionTrainDataset(args.data_root, args.augment, args.limit_train)
    sampler = EpochSampler(len(dataset), data_seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=device.type == "cuda", drop_last=True,
                        prefetch_factor=4 if args.workers else None)
    steps_per_epoch = len(loader)
    if steps_per_epoch == 0:
        raise SystemExit("training set is smaller than one batch")
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, total_steps // 2)

    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER)
    model = DualEncoder(pretrained=True).to(device)
    loss_fn = losses.build_loss(args, len(dataset)).to(device)
    frozen_prefixes = ["visual_encoder.conv1.", "visual_encoder.bn1."] if args.freeze_stages >= 1 else []
    frozen_prefixes += [f"visual_encoder.layer{k}." for k in range(1, args.freeze_stages)]
    n_frozen = 0
    for name, p in model.named_parameters():
        if name.startswith(tuple(frozen_prefixes)):
            p.requires_grad_(False)
            n_frozen += p.numel()
    bn_eval = [m for name, m in model.visual_encoder.named_modules()
               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
               and (args.freeze_bn or f"visual_encoder.{name}.".startswith(tuple(frozen_prefixes)))]
    if args.freeze_bn or args.freeze_stages:
        print(f"freeze: {n_frozen:,} parameters frozen ({frozen_prefixes or 'none'}), "
              f"{len(bn_eval)} BatchNorm layers kept in eval mode")
    optimizer = optim.build_optimizer(
        args.optimizer,
        optim.param_groups(model, loss_fn, args.lr, args.weight_decay, args.backbone_lr_mult,
                           args.vision_lr_mult, args.text_lr_mult))
    # Loss scaling is only needed for fp16.
    use_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ema_model = copy.deepcopy(model).eval() if args.ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_float = [t for t in ema_model.state_dict().values() if t.is_floating_point()]
        live_float = [t for t in model.state_dict().values() if t.is_floating_point()]
        ema_best = -1.0

    start_epoch, best = 0, -1.0
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        loss_fn.load_state_dict(state["loss"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best = state["epoch"], state["best"]
        if ema_model is not None and "ema" in state:
            ema_model.load_state_dict(state["ema"])
            ema_best = state.get("ema_best", -1.0)
        print(f"resumed from {last} after epoch {start_epoch}")
    elif args.save_init:
        save_atomic({"model": model.state_dict(), "epoch": 0}, out / "init.pt")
        print(f"saved the initial weights to {out / 'init.pt'}")

    print(f"{len(dataset)} pairs, {steps_per_epoch} steps/epoch, device={device}, loss={args.loss}, "
          f"optimizer={args.optimizer}, lr={args.lr}")
    gamma_note = (f"cosine 1 -> {args.gamma_min} over {gamma_decay} epochs" if args.gamma_min is not None
                  else args.gamma)
    print(f"seed={args.seed} (initial weights), data_seed={data_seed} (batch order, augmentation), "
          f"gamma={gamma_note}, cyclip_lambda={args.cyclip_lambda}, "
          f"learning rates={sorted({group['base_lr'] for group in optimizer.param_groups})}")

    for epoch in range(start_epoch, args.epochs):
        sampler.epoch = epoch
        # Seed per epoch so a resumed run draws the same augmentations and dropout masks.
        epoch_seed = data_seed * 1000 + epoch
        random.seed(epoch_seed)
        np.random.seed(epoch_seed)
        torch.manual_seed(epoch_seed)
        if args.tau_final is not None:
            progress = epoch / max(1, args.epochs - 1)
            loss_fn.tau = args.tau_final + 0.5 * (args.tau - args.tau_final) * (1 + math.cos(math.pi * progress))
        if args.gamma_min is not None:
            loss_fn.gamma = losses.cosine_gamma(epoch, gamma_decay, args.gamma_min)

        model.train()
        for m in bn_eval:
            m.eval()
        running, started = 0.0, time.time()
        for step, (images, captions, idx) in enumerate(loader):
            global_step = epoch * steps_per_epoch + step
            optim.set_lr(optimizer, optim.lr_factor(global_step, total_steps, warmup_steps, args.min_lr_ratio))
            images = images.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            tokens = tokenize(tokenizer, captions).to(device)

            with amp_context(device):
                img, txt = model(images, tokens)
            loss = loss_fn(img.float(), txt.float(), idx)
            if args.cyclip_lambda:
                loss = loss + args.cyclip_lambda * losses.cyclic_consistency(img.float(), txt.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch + 1}, step {step}")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema_model is not None:
                with torch.no_grad():
                    decay = args.ema if epoch >= args.ema_start_epoch else 0.0
                    torch._foreach_mul_(ema_float, decay)
                    torch._foreach_add_(ema_float, live_float, alpha=1.0 - decay)
                    for name, buf in model.named_buffers():
                        if not buf.is_floating_point():
                            ema_model.get_buffer(name).copy_(buf)

            running += loss.item()
            if args.log_every and step % args.log_every == 0:
                rate = (time.time() - started) / (step + 1)
                stats = " ".join(f"{k}={v:.5f}" for k, v in loss_fn.stats().items())
                print(f"epoch {epoch + 1}/{args.epochs} step {step}/{steps_per_epoch} "
                      f"loss {loss.item():.4f} lr {optimizer.param_groups[0]['lr']:.2e} "
                      f"{rate:.3f}s/step {stats}", flush=True)

        record = {"epoch": epoch + 1, "loss": running / steps_per_epoch,
                  "train_seconds": round(time.time() - started, 1), **loss_fn.stats()}
        if args.gamma_min is not None:
            record["gamma"] = loss_fn.gamma

        final_epoch = epoch + 1 == args.epochs
        if args.eval_every and ((epoch + 1) % args.eval_every == 0 or final_epoch):
            metrics = evaluate_all(model, tokenizer, args.data_root, device, args.workers, args.zs_norm,
                                   args.limit_retrieval, args.limit_zeroshot)
            record.update(metrics)
            if metrics["average"] > best:
                best = metrics["average"]
                save_atomic({"model": model.state_dict(), "epoch": epoch + 1, "metrics": metrics}, out / "best.pt")
            if ema_model is not None:
                ema_metrics = evaluate_all(ema_model, tokenizer, args.data_root, device, args.workers,
                                           args.zs_norm, args.limit_retrieval, args.limit_zeroshot)
                record.update({f"ema_{k}": v for k, v in ema_metrics.items()})
                if ema_metrics["average"] > ema_best:
                    ema_best = ema_metrics["average"]
                    save_atomic({"model": ema_model.state_dict(), "epoch": epoch + 1, "metrics": ema_metrics,
                                 "ema": args.ema, "ema_start_epoch": args.ema_start_epoch}, out / "ema.pt")

        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

        save_atomic({"model": model.state_dict(), "loss": loss_fn.state_dict(),
                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": epoch + 1, "best": best,
                     **({"ema": ema_model.state_dict(), "ema_best": ema_best} if ema_model is not None else {})},
                    last)
        if args.stop_after_epoch and epoch + 1 >= args.stop_after_epoch and not final_epoch:
            print(f"stopping after epoch {epoch + 1} as requested")
            return

    save_atomic({"model": model.state_dict(), "epoch": args.epochs}, out / "final.pt")
    last.unlink(missing_ok=True)
    print(f"done. best validation average: {best:.3f}")


if __name__ == "__main__":
    main()
