"""Optimizers, parameter groups and the learning-rate schedule."""

import math

import torch

# Starting points only. Different optimizers need very different learning rates,
# so tune lr for each before drawing conclusions from the comparison.
DEFAULTS = {
    "adamw": {"lr": 2e-4, "weight_decay": 0.02},
    "adam": {"lr": 2e-4, "weight_decay": 0.02},
    "nadam": {"lr": 2e-4, "weight_decay": 0.02},
    "radam": {"lr": 2e-4, "weight_decay": 0.02},
    "lion": {"lr": 2e-5, "weight_decay": 0.1},
    "sgd": {"lr": 2e-2, "weight_decay": 1e-4},
}


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al., 2023): sign of a momentum buffer, decoupled weight decay."""

    def __init__(self, params, lr=2e-5, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["exp_avg"] = torch.zeros_like(p)
                m = state["exp_avg"]
                p.mul_(1 - group["lr"] * group["weight_decay"])
                update = m.mul(beta1).add(p.grad, alpha=1 - beta1).sign_()
                p.add_(update, alpha=-group["lr"])
                m.mul_(beta2).add_(p.grad, alpha=1 - beta2)
        return loss


def param_groups(model, loss_fn, lr, weight_decay, backbone_lr_mult=1.0, vision_lr_mult=None,
                 text_lr_mult=None):
    """No weight decay on biases/norms/loss parameters; optional slower pretrained backbones.

    backbone_lr_mult applies to both pretrained encoders. vision_lr_mult and
    text_lr_mult, when given, replace it for the image or the text encoder alone.
    """
    vision_mult = backbone_lr_mult if vision_lr_mult is None else vision_lr_mult
    text_mult = backbone_lr_mult if text_lr_mult is None else text_lr_mult
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("visual_encoder."):
            mult = vision_mult
        elif name.startswith("text_encoder."):
            mult = text_mult
        else:
            mult = 1.0
        wd = 0.0 if p.ndim <= 1 else weight_decay
        groups.setdefault((mult, wd), []).append(p)
    loss_params = [p for p in loss_fn.parameters() if p.requires_grad]
    if loss_params:
        groups.setdefault((1.0, 0.0), []).extend(loss_params)
    return [
        {"params": params, "lr": lr * mult, "base_lr": lr * mult, "weight_decay": wd}
        for (mult, wd), params in groups.items()
    ]


def build_optimizer(name, groups):
    if name == "adamw":
        return torch.optim.AdamW(groups)
    if name == "adam":  # classic Adam: L2 penalty added to the gradient
        return torch.optim.Adam(groups)
    if name == "nadam":
        return torch.optim.NAdam(groups, decoupled_weight_decay=True)
    if name == "radam":
        return torch.optim.RAdam(groups, decoupled_weight_decay=True)
    if name == "lion":
        return Lion(groups)
    if name == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, nesterov=True)
    raise ValueError(f"unknown optimizer {name}")


def lr_factor(step, total_steps, warmup_steps, min_ratio):
    """Linear warmup followed by cosine decay to min_ratio, both per iteration."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_ratio + 0.5 * (1 - min_ratio) * (1 + math.cos(math.pi * min(1.0, progress)))


def set_lr(optimizer, factor):
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor
