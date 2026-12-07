"""Checks the losses, retrieval recall, LR schedule and Lion against direct implementations of the formulas.

Run: python -m unittest discover tests
"""

import math
import unittest

import torch
import torch.nn.functional as F

from clipx.evaluate import recall_at_k
from clipx.losses import CLIPLoss, DCLLoss, ISogCLRLoss, SigLIPLoss, SogCLRLoss
from clipx.optim import Lion, lr_factor

M, D, TAU = 8, 16, 0.1


def features(seed):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(M, D, generator=g, dtype=torch.float64), dim=-1)


def g_value(a, b, i, tau):
    """g_1(w, x_i, B) of the project description, written as a plain loop."""
    terms = [torch.exp((a[i] @ b[j] - a[i] @ b[i]) / tau) for j in range(M) if j != i]
    return sum(terms) / (M - 1)


class LossTests(unittest.TestCase):
    def setUp(self):
        self.img, self.txt = features(0), features(1)
        self.idx = torch.arange(M)

    def grads(self, loss_fn):
        a, b = self.img.clone().requires_grad_(), self.txt.clone().requires_grad_()
        loss_fn(a, b).backward()
        return a.grad, b.grad

    def sogclr(self, cls=SogCLRLoss, **kwargs):
        return cls(M, tau=TAU, **kwargs).double()

    def test_sogclr_first_step_equals_dcl_gradient(self):
        # With u = g(batch) the estimator is exactly the gradient of tau * log g.
        sog = self.grads(lambda a, b: self.sogclr()(a, b, self.idx))
        dcl = self.grads(DCLLoss(TAU))
        for x, y in zip(sog, dcl):
            torch.testing.assert_close(x, y)

    def test_sogclr_matches_equations_2_and_3(self):
        loss_fn = self.sogclr(gamma=0.8, eps=1e-3)
        u_old = torch.linspace(0.5, 2.0, M, dtype=torch.float64)
        loss_fn.log_u_img.copy_(u_old.log())
        loss_fn.log_u_txt.copy_(u_old.log())

        def reference(a, b):
            total = 0
            for x, y in ((a, b), (b, a)):
                for i in range(M):
                    g = g_value(x, y, i, TAU)
                    u = 0.2 * u_old[i] + 0.8 * g.detach()
                    total = total + TAU / M * g / (1e-3 + u)
            return total

        expected = self.grads(reference)
        actual = self.grads(lambda a, b: loss_fn(a, b, self.idx))
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y)
        g0 = g_value(self.img, self.txt, 0, TAU)
        torch.testing.assert_close(loss_fn.log_u_img[0].exp(), 0.2 * u_old[0] + 0.8 * g0)

    def test_isogclr_temperature_gradient(self):
        # First visit with beta=1: tau moves by -eta * d/dtau [tau log g(tau) + rho tau].
        loss_fn = self.sogclr(ISogCLRLoss, rho=2.0, eta=1e-3, beta=1.0, tau_min=1e-3, tau_max=1.0)
        tau = torch.full((M,), TAU, dtype=torch.float64, requires_grad=True)
        objective = sum(tau[i] * torch.log(g_value(self.img, self.txt, i, tau[i])) + 2.0 * tau[i]
                        for i in range(M))
        objective.backward()
        loss_fn(self.img, self.txt, self.idx)
        torch.testing.assert_close(loss_fn.tau_img, TAU - 1e-3 * tau.grad)

    def test_clip_matches_manual_formula(self):
        logits = self.img @ self.txt.t() / TAU
        expected = -(logits.log_softmax(1).diagonal().mean() + logits.log_softmax(0).diagonal().mean()) / 2
        torch.testing.assert_close(CLIPLoss(TAU).double()(self.img, self.txt), expected, rtol=1e-5, atol=1e-5)

    def test_siglip_initial_value(self):
        zeros = torch.zeros(M, D)
        loss = SigLIPLoss()(zeros, zeros)
        pos, neg = math.log1p(math.exp(10)), math.log1p(math.exp(-10))
        self.assertAlmostEqual(loss.item(), pos + (M - 1) * neg, places=4)

    def test_small_temperature_stays_finite(self):
        img, txt = self.img.float().requires_grad_(), self.txt.float()
        for cls in (SogCLRLoss, ISogCLRLoss):
            loss_fn = cls(M, tau=0.005)
            for _ in range(3):
                loss = loss_fn(img, txt, self.idx)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(img.grad).all())


class UtilityTests(unittest.TestCase):
    def test_recall(self):
        # image 0 owns texts 0,1 and image 1 owns texts 2,3
        sims = torch.tensor([[0.9, 0.1, 0.4, 0.0], [0.8, 0.5, 0.3, 0.7]])
        r = recall_at_k(sims, [0, 0, 1, 1], ks=(1,))
        self.assertEqual(r["txt_r1"], 50.0)  # image 1 retrieves text 0 first
        self.assertEqual(r["img_r1"], 50.0)  # only texts 0 and 3 are right

    def test_schedule(self):
        self.assertAlmostEqual(lr_factor(0, 100, 10, 0.0), 0.1)
        self.assertAlmostEqual(lr_factor(10, 100, 10, 0.0), 1.0)
        self.assertAlmostEqual(lr_factor(100, 100, 10, 0.005), 0.005)

    def test_lion_first_step_moves_by_lr_against_gradient_sign(self):
        p = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
        opt = Lion([p], lr=0.1)
        p.grad = torch.tensor([3.0, -0.5])
        opt.step()
        torch.testing.assert_close(p.data, torch.tensor([0.9, -0.9]))


if __name__ == "__main__":
    unittest.main()
