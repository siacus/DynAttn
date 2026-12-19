"""CPU checks for the study designs, forecast heads and scores."""

import unittest

import numpy as np
import torch
from dynattn_head_options import DynAttnHead

import study
from diagnostics import nb_kl
from paired_data import FAMILIES, benchmark_case, case
from promotion_data import data, inputs
from scoring import score_quantiles


class SimulationTests(unittest.TestCase):
    def test_paired_gaussian(self):
        iid, _, _ = case("iid", "gaussian", 1)
        y, truth, _ = case("conditional", "gaussian", 1)
        benchmark, _, _ = benchmark_case("gaussian", 1)
        np.testing.assert_array_equal(benchmark, y[:1500])
        np.testing.assert_allclose(truth["mu"], 5 + 0.9 * (np.r_[5.0, y[:-1]] - 5))
        np.testing.assert_allclose(y - truth["mu"], iid - 5, atol=1e-12)
        self.assertEqual(len(y) - study.COMMON_FIRST + 1, 2494)

    def test_count_support(self):
        y, truth, _ = benchmark_case("zinb", 11)
        self.assertTrue(np.all((y >= 0) & (y == np.floor(y))))
        np.testing.assert_allclose(
            truth["mu"] * (1 - truth["pi"]), 3.5 + 0.4 * (np.r_[3.5, y[:-1]] - 3.5)
        )

    def test_calendar_alignment(self):
        y, c = data()
        self.assertEqual(len(y), 2560)
        origin = 2250
        x = inputs(y, c, [origin], 0, 1)
        np.testing.assert_array_equal(x[0, :, 0], y[origin - 10 : origin])
        np.testing.assert_array_equal(x[0, :, 1], np.r_[np.zeros(9), 1])
        y[origin:] = np.nan
        np.testing.assert_array_equal(inputs(y, c, [origin], 0, 1), x)

    def test_point_mass(self):
        y = np.array([1.0, -2.0, 5.0])
        q = np.full((3, 9), 2.0)
        crps, crossing = score_quantiles(y, q)
        np.testing.assert_allclose(crps, np.abs(y - 2.0))
        self.assertFalse(crossing.any())

    def test_nb_size_diagnostic(self):
        mu = np.array([1.0, 2.0, 5.0, 8.0])
        reset, fitted = nb_kl(mu, mu, np.full_like(mu, 0.5))
        np.testing.assert_allclose([reset, fitted], 0, atol=1.0e-10)
        reset, fitted = nb_kl(mu, mu, np.ones_like(mu))
        self.assertAlmostEqual(reset, 0.0)
        self.assertGreater(fitted, 0.0)

    @torch.inference_mode()
    def test_direct_gaussian(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)
        x = torch.randn(2, 30, 2)
        forecast = DynAttnHead(study.Model("gaussian", "direct", 2), "gaussian").eval()
        p, _ = forecast(x, H=30, reference_mean=x[:, :, 0].mean(dim=1))
        self.assertEqual(p["mu"].shape, (2, 30))
        self.assertTrue((p["sigma"] > 0).all())

    @torch.inference_mode()
    def test_heads(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)
        x = torch.randn(2, 50, 1)
        for family in FAMILIES:
            with self.subTest(family=family):
                forecast = DynAttnHead(study.model(family, "cpu"), family).eval()
                y = torch.full((2, 1), 0.2 if family == "beta" else 3.0)
                p, _ = forecast(x, H=1, reference_mean=y[:, 0])
                for value in (study.mean(p, family), study.log_prob(y, p, family)):
                    self.assertEqual(value.shape, y.shape)
                    self.assertTrue(torch.isfinite(value).all())


if __name__ == "__main__":
    unittest.main()
