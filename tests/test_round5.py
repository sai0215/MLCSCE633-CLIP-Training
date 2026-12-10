"""Checks the round-5 additions: data seed, gamma schedule, CyCLIP term, lr groups, merging.

Run: python -m unittest discover tests
"""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import train
from clipx import merge
from clipx.losses import SogCLRLoss, cosine_gamma, cyclic_consistency
from clipx.optim import param_groups


def parse(*extra):
    return train.parse_args(["--output_dir", "unused", *extra])


def rejected(*extra):
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            parse(*extra)
        except SystemExit:
            return True
    return False


class SeedTests(unittest.TestCase):
    def test_data_seed_defaults_to_seed_and_is_separate(self):
        self.assertIsNone(parse().data_seed)
        args = parse("--data_seed", "3")
        self.assertEqual((args.seed, args.data_seed), (42, 3))

    def test_batch_order_follows_the_sampler_seed(self):
        def order(seed, epoch=0):
            sampler = train.EpochSampler(200, seed)
            sampler.epoch = epoch
            return list(sampler)

        self.assertEqual(order(42), order(42))
        self.assertNotEqual(order(42), order(1))
        self.assertNotEqual(order(1, epoch=0), order(1, epoch=1))
        self.assertEqual(sorted(order(1)), list(range(200)))


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "config.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_config_saved_before_round5_still_matches(self):
        args = parse("--loss", "isogclr", "--optimizer", "sgd", "--lr", "5e-2")
        old = {k: v for k, v in vars(args).items() if k not in train.RUNTIME_ARGS}
        for added in ("data_seed", "gamma_min", "gamma_decay_epochs", "cyclip_lambda",
                      "vision_lr_mult", "text_lr_mult"):
            del old[added]
        self.path.write_text(json.dumps(old))
        train.check_config(args, self.path)  # must not raise

    def test_changed_setting_is_refused(self):
        train.check_config(parse("--data_seed", "1"), self.path)
        train.check_config(parse("--data_seed", "1", "--save_init"), self.path)  # runtime only
        with self.assertRaises(SystemExit):
            train.check_config(parse("--data_seed", "2"), self.path)


class GammaTests(unittest.TestCase):
    def test_schedule_matches_fastclip(self):
        self.assertAlmostEqual(cosine_gamma(0, 15, 0.2), 1.0)
        self.assertAlmostEqual(cosine_gamma(5, 15, 0.2), 0.5 * (1 + math.cos(math.pi / 3)) * 0.8 + 0.2)
        self.assertAlmostEqual(cosine_gamma(15, 15, 0.2), 0.2)
        self.assertAlmostEqual(cosine_gamma(29, 15, 0.2), 0.2)
        values = [cosine_gamma(e, 15, 0.2) for e in range(30)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_arguments(self):
        self.assertTrue(rejected("--loss", "clip", "--gamma_min", "0.2"))
        self.assertTrue(rejected("--gamma_min", "0"))
        self.assertTrue(rejected("--gamma_decay_epochs", "5"))
        self.assertTrue(rejected("--cyclip_lambda", "-1"))
        self.assertEqual(parse("--loss", "isogclr", "--gamma_min", "0.2").gamma_min, 0.2)

    def test_gamma_one_uses_the_current_batch(self):
        g = torch.Generator().manual_seed(0)
        img = F.normalize(torch.randn(8, 16, generator=g), dim=-1)
        txt = F.normalize(torch.randn(8, 16, generator=g), dim=-1)
        idx = torch.arange(8)
        loss_fn = SogCLRLoss(8, tau=0.1)
        loss_fn(img, txt, idx)
        loss_fn.gamma = cosine_gamma(0, 15, 0.2)
        loss = loss_fn(txt, img, idx)  # different features, so u must change completely
        fresh = SogCLRLoss(8, tau=0.1)
        fresh(txt, img, idx)
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(loss_fn.log_u_img, fresh.log_u_img)


class CyclicTests(unittest.TestCase):
    def test_matches_the_paper_formula(self):
        g = torch.Generator().manual_seed(1)
        img = F.normalize(torch.randn(5, 7, generator=g, dtype=torch.float64), dim=-1)
        txt = F.normalize(torch.randn(5, 7, generator=g, dtype=torch.float64), dim=-1)
        cross = sum((img[j] @ txt[k] - img[k] @ txt[j]) ** 2 for j in range(5) for k in range(5)) / 5
        inmodal = sum((img[j] @ img[k] - txt[k] @ txt[j]) ** 2 for j in range(5) for k in range(5)) / 5
        torch.testing.assert_close(cyclic_consistency(img, txt), cross + inmodal)

    def test_zero_when_the_two_spaces_agree(self):
        img = F.normalize(torch.randn(6, 4), dim=-1)
        self.assertAlmostEqual(cyclic_consistency(img, img.clone()).item(), 0.0, places=6)


class Towers(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = nn.Linear(4, 4)
        self.text_encoder = nn.Linear(4, 4)
        self.vision_proj = nn.Linear(4, 2)
        self.text_proj = nn.Linear(4, 2)


class ParamGroupTests(unittest.TestCase):
    def rates(self, **kwargs):
        model = Towers()
        groups = param_groups(model, nn.Module(), 1.0, 0.1, **kwargs)
        by_param = {id(p): g["lr"] for g in groups for p in g["params"]}
        self.assertEqual(len(by_param), len(list(model.parameters())))
        return {name: by_param[id(p)] for name, p in model.named_parameters()}

    def test_default_slows_both_encoders_together(self):
        rates = self.rates(backbone_lr_mult=0.2)
        self.assertEqual(rates["visual_encoder.weight"], 0.2)
        self.assertEqual(rates["text_encoder.weight"], 0.2)
        self.assertEqual(rates["vision_proj.weight"], 1.0)

    def test_one_tower_can_be_slowed_alone(self):
        rates = self.rates(vision_lr_mult=0.2)
        self.assertEqual(rates["visual_encoder.weight"], 0.2)
        self.assertEqual(rates["visual_encoder.bias"], 0.2)
        self.assertEqual(rates["text_encoder.weight"], 1.0)
        self.assertEqual(rates["text_proj.weight"], 1.0)
        rates = self.rates(backbone_lr_mult=0.5, text_lr_mult=0.1)
        self.assertEqual((rates["visual_encoder.weight"], rates["text_encoder.weight"]), (0.5, 0.1))


class MergeTests(unittest.TestCase):
    def test_average(self):
        a = {"w": torch.tensor([0.0, 4.0]), "n": torch.tensor(7)}
        b = {"w": torch.tensor([4.0, 0.0]), "n": torch.tensor(9)}
        merged = merge.average([a, b], [3, 1])
        torch.testing.assert_close(merged["w"], torch.tensor([1.0, 3.0]))
        self.assertEqual(merged["n"].item(), 7)
        with self.assertRaises(ValueError):
            merge.average([a, {"other": torch.zeros(2)}])

    def stock(self, n, signal=2.0, noise=1.0):
        """n runs = shared movement of length `signal` plus orthogonal noise of length `noise`."""
        w0 = torch.full((n + 1,), 0.5)
        centre = w0.clone()
        centre[0] += signal
        states = []
        for i in range(n):
            w = centre.clone()
            w[i + 1] += noise
            states.append({"visual_encoder.w": w, "visual_encoder.bn.running_mean": torch.tensor([float(i)]),
                           "visual_encoder.bn.num_batches_tracked": torch.tensor(i + 5)})
        init = {"visual_encoder.w": w0, "visual_encoder.bn.running_mean": torch.tensor([100.0]),
                "visual_encoder.bn.num_batches_tracked": torch.tensor(0)}
        return states, init, centre

    def test_model_stock_formula(self):
        for n in (2, 3):
            states, init, centre = self.stock(n)
            merged, rows = merge.model_stock(states, init)
            cos = 4.0 / 5.0  # signal^2 / (signal^2 + noise^2)
            t = n * cos / (1 + (n - 1) * cos)
            self.assertAlmostEqual(rows[0]["cos"], cos, places=6)
            self.assertAlmostEqual(rows[0]["t"], t, places=6)
            mean = sum(s["visual_encoder.w"] for s in states) / n
            torch.testing.assert_close(merged["visual_encoder.w"], t * mean + (1 - t) * init["visual_encoder.w"])
            # the point of the method: closer to the centre of the runs than their average is
            self.assertLess((merged["visual_encoder.w"] - centre).norm(), (mean - centre).norm())
            # BatchNorm statistics are averaged without the pull; counters are copied
            self.assertAlmostEqual(merged["visual_encoder.bn.running_mean"].item(), (n - 1) / 2)
            self.assertEqual(merged["visual_encoder.bn.num_batches_tracked"].item(), 5)
            self.assertAlmostEqual(merge.summarise(rows)["visual_encoder"]["cos"], cos, places=6)

    def test_model_stock_edge_cases(self):
        states, init, _ = self.stock(2, noise=0.0)  # identical runs: plain average
        merged, rows = merge.model_stock(states, init)
        torch.testing.assert_close(merged["visual_encoder.w"], states[0]["visual_encoder.w"])
        self.assertAlmostEqual(rows[0]["t"], 1.0)
        unchanged = [dict(init), dict(init)]  # nothing moved: stays at the initial weights
        merged, _ = merge.model_stock(unchanged, init)
        torch.testing.assert_close(merged["visual_encoder.w"], init["visual_encoder.w"])
        opposite = [{"w": torch.tensor([1.0, 0.0])}, {"w": torch.tensor([-1.0, 0.0])}]
        merged, rows = merge.model_stock(opposite, {"w": torch.zeros(2)})
        self.assertEqual(rows[0]["t"], 0.0)  # cos clipped at 0: back to the initial weights
        with self.assertRaises(ValueError):
            merge.model_stock(states[:1], init)


if __name__ == "__main__":
    unittest.main()
