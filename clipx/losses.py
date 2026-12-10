"""Contrastive losses.

Every loss has the signature forward(img, txt, idx) -> scalar, where img and txt
are L2-normalised [m, d] features and idx holds the dataset index of each pair.

    clip     mini-batch InfoNCE, fixed or learnable temperature
    dcl      decoupled contrastive loss (positive removed from the denominator)
    siglip   pairwise sigmoid loss
    sogclr   global contrastive loss with per-sample moving averages u
    isogclr  sogclr plus a learned temperature for every image and every text
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _negative_diffs(sim):
    """d[i, k] = s(i, j_k) - s(i, i) over the m-1 negatives j_k of anchor i."""
    m = sim.size(0)
    off_diagonal = ~torch.eye(m, dtype=torch.bool, device=sim.device)
    return (sim - sim.diagonal()[:, None])[off_diagonal].view(m, m - 1)


class CLIPLoss(nn.Module):
    def __init__(self, tau=0.01, learnable=False, tau_min=0.01):
        # tau_min = 0.01 caps the logit scale 1/tau at 100, as in CLIP.
        super().__init__()
        log_tau = torch.tensor(math.log(tau))
        if learnable:
            self.log_tau = nn.Parameter(log_tau)
        else:
            self.register_buffer("log_tau", log_tau)
        self.learnable = learnable
        self.tau_min = tau_min

    def forward(self, img, txt, idx=None):
        if self.learnable:
            with torch.no_grad():
                self.log_tau.clamp_(math.log(self.tau_min), math.log(1.0))
        logits = img @ txt.t() / self.log_tau.exp()
        labels = torch.arange(img.size(0), device=img.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

    def stats(self):
        return {"tau": self.log_tau.exp().item()}


class DCLLoss(nn.Module):
    """tau * log mean_j exp(d_ij / tau), averaged over anchors, in both directions."""

    def __init__(self, tau=0.01):
        super().__init__()
        self.tau = tau

    def forward(self, img, txt, idx=None):
        sim = img @ txt.t()
        loss = 0.0
        for s in (sim, sim.t()):
            logits = _negative_diffs(s) / self.tau
            loss = loss + self.tau * (torch.logsumexp(logits, dim=1) - math.log(logits.size(1))).mean()
        return loss

    def stats(self):
        return {"tau": self.tau}


class SigLIPLoss(nn.Module):
    """Sigmoid loss (Zhai et al., 2023): every pair is an independent binary problem."""

    def __init__(self, init_scale=10.0, init_bias=-10.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))
        self.bias = nn.Parameter(torch.tensor(init_bias))

    def forward(self, img, txt, idx=None):
        m = img.size(0)
        logits = img @ txt.t() * self.log_scale.exp() + self.bias
        labels = 2 * torch.eye(m, device=img.device) - 1
        return -F.logsigmoid(labels * logits).sum() / m

    def stats(self):
        return {"scale": self.log_scale.exp().item(), "bias": self.bias.item()}


class SogCLRLoss(nn.Module):
    """SogCLR, equations (2) and (3) of the project description.

    u is stored as log(u) so exp(d / tau) cannot overflow at small tau. The
    returned value is a surrogate whose gradient equals the estimator G_t; its
    magnitude is not itself a meaningful loss and can be negative.
    """

    def __init__(self, num_samples, tau=0.01, gamma=0.8, eps=1e-14):
        super().__init__()
        self.tau = tau
        self.gamma = gamma
        self.log_eps = math.log(eps)
        # -inf marks "never visited"; checkpointed with the loss state_dict.
        self.register_buffer("log_u_img", torch.full((num_samples,), -math.inf))
        self.register_buffer("log_u_txt", torch.full((num_samples,), -math.inf))

    @torch.no_grad()
    def _update_u(self, buffer, idx, log_g):
        old = buffer[idx]
        if self.gamma >= 1.0:
            new = log_g
        else:
            moving = torch.logaddexp(old + math.log1p(-self.gamma), log_g + math.log(self.gamma))
            new = torch.where(torch.isneginf(old), log_g, moving)
        buffer[idx] = new
        return new

    def _direction(self, diffs, tau, buffer, idx):
        """Returns the surrogate loss, log u, and the detached negative weights."""
        num_neg = diffs.size(1)
        logits = diffs.detach() / tau
        log_g = torch.logsumexp(logits, dim=1) - math.log(num_neg)
        log_u = self._update_u(buffer, idx, log_g)
        log_denominator = torch.logaddexp(log_u, torch.full_like(log_u, self.log_eps))
        weights = torch.exp(logits - log_denominator[:, None]) / num_neg
        return (weights * diffs).sum(dim=1).mean(), log_u, weights

    def forward(self, img, txt, idx):
        sim = img @ txt.t()
        loss_img = self._direction(_negative_diffs(sim), self.tau, self.log_u_img, idx)[0]
        loss_txt = self._direction(_negative_diffs(sim.t()), self.tau, self.log_u_txt, idx)[0]
        return loss_img + loss_txt

    def stats(self):
        return {"tau": self.tau}


class ISogCLRLoss(SogCLRLoss):
    """SogCLR with per-sample temperatures, objective (4) of the project description.

    For anchor i the gradient of tau_i * log g_i(tau_i) + rho * tau_i is
        log u_i + rho - sum_j w_ij * d_ij / tau_i
    which is smoothed with momentum beta and applied with step size eta.

    The mini-batch estimate of (log g - weighted mean of d/tau) cannot go much
    below -log(m - 1), about -4.8 for m = 128. A rho above that value makes the
    gradient almost always positive and drives every tau to tau_min. Tune rho
    below it.
    """

    def __init__(self, num_samples, tau=0.01, gamma=0.8, eps=1e-14, rho=2.0, eta=1e-4,
                 beta=0.9, tau_min=0.005, tau_max=0.05):
        super().__init__(num_samples, tau, gamma, eps)
        self.rho, self.eta, self.beta = rho, eta, beta
        self.tau_min, self.tau_max = tau_min, tau_max
        self.register_buffer("tau_img", torch.full((num_samples,), float(tau)))
        self.register_buffer("tau_txt", torch.full((num_samples,), float(tau)))
        self.register_buffer("mom_img", torch.zeros(num_samples))
        self.register_buffer("mom_txt", torch.zeros(num_samples))
        self._last = {}

    @torch.no_grad()
    def _update_tau(self, tau_buffer, momentum, idx, tau, log_u, weights, diffs):
        grad = log_u + self.rho - (weights * diffs / tau[:, None]).sum(dim=1)
        # beta weights the NEW gradient (beta = 0.9 keeps 90% of it), the reverse of
        # Adam's convention; beta = 1 disables smoothing. Each tau_i (and its momentum)
        # only changes when sample i is in the batch, i.e. once per epoch.
        smoothed = (1 - self.beta) * momentum[idx] + self.beta * grad
        momentum[idx] = smoothed
        tau_buffer[idx] = (tau - self.eta * smoothed).clamp(self.tau_min, self.tau_max)

    def forward(self, img, txt, idx):
        sim = img @ txt.t()
        total = 0.0
        for name, s, u, tau_buffer, momentum in (
            ("img", sim, self.log_u_img, self.tau_img, self.mom_img),
            ("txt", sim.t(), self.log_u_txt, self.tau_txt, self.mom_txt),
        ):
            diffs = _negative_diffs(s)
            tau = tau_buffer[idx]  # advanced indexing copies, so this stays the old value
            loss, log_u, weights = self._direction(diffs, tau[:, None], u, idx)
            self._update_tau(tau_buffer, momentum, idx, tau, log_u, weights, diffs.detach())
            self._last[f"tau_{name}"] = tau_buffer[idx].mean()
            total = total + loss
        return total

    def stats(self):
        return {name: value.item() for name, value in self._last.items()}


def cosine_gamma(epoch, decay_epochs, gamma_min):
    """FastCLIP's schedule for the moving-average weight gamma (Wei et al., 2024).

    gamma starts at 1, so u follows the current batch while the encoders change fast,
    and follows a cosine down to gamma_min over decay_epochs, where it stays. epoch is
    0-based, as in gamma_t = 0.5 (1 + cos(pi * epoch / E)) (1 - gamma_min) + gamma_min.
    """
    progress = min(epoch, decay_epochs) / max(1, decay_epochs)
    return gamma_min + 0.5 * (1.0 - gamma_min) * (1.0 + math.cos(math.pi * progress))


def cyclic_consistency(img, txt):
    """CyCLIP regulariser (Goel et al., 2022): cross-modal plus in-modal cyclic consistency.

    Each term is (1/m) * the sum over all pairs (j, k) of a squared difference of
    similarities, as in the paper. It only uses the m pairs of the current batch.
    """
    m = img.size(0)
    sim = img @ txt.t()
    cross_modal = (sim - sim.t()).square().sum() / m
    in_modal = (img @ img.t() - txt @ txt.t()).square().sum() / m
    return cross_modal + in_modal


LOSSES = ("clip", "dcl", "siglip", "sogclr", "isogclr")


def build_loss(args, num_samples):
    if args.loss == "clip":
        return CLIPLoss(args.tau, args.learnable_tau)
    if args.loss == "dcl":
        return DCLLoss(args.tau)
    if args.loss == "siglip":
        return SigLIPLoss()
    if args.loss == "sogclr":
        return SogCLRLoss(num_samples, args.tau, args.gamma)
    if args.loss == "isogclr":
        return ISogCLRLoss(num_samples, args.tau, args.gamma, rho=args.rho, eta=args.eta_tau,
                           tau_min=args.tau_min, tau_max=args.tau_max)
    raise ValueError(f"unknown loss {args.loss}")
