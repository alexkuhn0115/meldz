import unittest
from unittest import mock

import numpy as np

from meldz.model import (
    _gibbs_effective_sample_size,
    _require_total_effective_draws,
    _summarize_total_effective_draws,
    sample_truncated_mvn_linear,
)


class TruncatedMvnSamplerTests(unittest.TestCase):
    def test_fallback_starts_from_an_accepted_tail_draw(self):
        samples, sampling = sample_truncated_mvn_linear(
            np.random.default_rng(17),
            mean=np.array([-2.5]),
            cov=np.array([[1.0]]),
            D=np.array([[1.0]]),
            d=np.array([0.0]),
            n=500,
            batch_size=100,
            max_draws=100,
            return_sampling_summary=True,
        )

        self.assertEqual(samples.shape, (500, 1))
        self.assertTrue(np.all(samples[:, 0] >= 0.0))
        self.assertAlmostEqual(float(np.mean(samples[:, 0])), 0.323, delta=0.04)
        self.assertGreater(sampling["n_rejection"], 0)
        self.assertGreater(sampling["gibbs_min_ess"], 0)
        self.assertAlmostEqual(
            sampling["effective_draws"],
            sampling["n_rejection"] + sampling["gibbs_min_ess"],
        )

    def test_rejects_gibbs_fallback_without_a_stationary_start(self):
        with self.assertRaisesRegex(RuntimeError, "stationary starting draw"):
            sample_truncated_mvn_linear(
                np.random.default_rng(17),
                mean=np.array([-10.0]),
                cov=np.array([[1.0]]),
                D=np.array([[1.0]]),
                d=np.array([0.0]),
                n=2,
                batch_size=1,
                max_draws=1,
            )

    def test_uses_feasible_initializer_when_rejection_finds_no_draw(self):
        samples, sampling = sample_truncated_mvn_linear(
            np.random.default_rng(17),
            mean=np.array([-10.0]),
            cov=np.array([[1.0]]),
            D=np.array([[1.0]]),
            d=np.array([0.0]),
            n=20,
            batch_size=1,
            max_draws=1,
            fallback_initial=np.array([0.1]),
            gibbs_burnin=25,
            return_sampling_summary=True,
        )

        self.assertEqual(samples.shape, (20, 1))
        self.assertTrue(np.all(samples[:, 0] >= 0.0))
        self.assertEqual(sampling["initialization"], "feasible_fallback")
        self.assertEqual(sampling["n_burnin"], 25)
        self.assertEqual(sampling["n_raw"], 20)

    def test_fallback_is_reproducible_and_satisfies_linear_constraints(self):
        kwargs = {
            "mean": np.array([-1.0, -1.0]),
            "cov": np.array([[1.0, 0.6], [0.6, 1.2]]),
            "D": np.array(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [-2.0, 1.0],
                ]
            ),
            "d": np.zeros(3),
            "n": 40,
            "batch_size": 1000,
            "max_draws": 1000,
        }

        left = sample_truncated_mvn_linear(np.random.default_rng(23), **kwargs)
        right = sample_truncated_mvn_linear(np.random.default_rng(23), **kwargs)

        np.testing.assert_allclose(left, right)
        self.assertTrue(np.all((kwargs["D"] @ left.T).T >= -1.0e-10))

    def test_batch_means_ess_distinguishes_iid_and_sticky_draws(self):
        rng = np.random.default_rng(91)
        iid = rng.normal(size=(1000, 2))
        self.assertGreater(_gibbs_effective_sample_size(iid), 500)

        innovations = rng.normal(scale=0.02, size=1000)
        sticky = np.empty(1000)
        sticky[0] = innovations[0]
        for index in range(1, len(sticky)):
            sticky[index] = 0.999 * sticky[index - 1] + innovations[index]
        self.assertLess(_gibbs_effective_sample_size(sticky[:, None]), 100)

    def test_ess_uses_nonoverlapping_square_root_batch_means(self):
        samples = np.arange(16.0)[:, None]
        ess = _gibbs_effective_sample_size(samples)

        batch_size = 4
        batch_means = samples[:, 0].reshape(4, batch_size).mean(axis=1)
        long_run_variance = batch_size * np.var(batch_means, ddof=1)
        expected = 16 * np.var(samples[:, 0], ddof=1) / long_run_variance
        self.assertAlmostEqual(ess, expected)

    @mock.patch("meldz.model._gibbs_effective_sample_size", return_value=100.0)
    def test_reports_low_effective_sample_size_for_caller(self, _ess):
        _, sampling = sample_truncated_mvn_linear(
            np.random.default_rng(17),
            mean=np.array([-2.5]),
            cov=np.array([[1.0]]),
            D=np.array([[1.0]]),
            d=np.array([0.0]),
            n=500,
            batch_size=100,
            max_draws=100,
            return_sampling_summary=True,
        )

        self.assertEqual(sampling["gibbs_min_ess"], 100.0)
        self.assertEqual(
            sampling["effective_draws"],
            sampling["n_rejection"] + 100.0,
        )

    def test_requires_total_rejection_plus_gibbs_ess_to_reach_request(self):
        summaries = [
            {"effective_draws": 600.0},
            {"effective_draws": 400.0},
        ]
        self.assertEqual(_require_total_effective_draws(summaries, 1000), 1000.0)

        with self.assertRaisesRegex(RuntimeError, "999.9.*1000"):
            _require_total_effective_draws(
                [{"effective_draws": 600.0}, {"effective_draws": 399.9}],
                1000,
            )

    def test_low_ess_can_be_reported_without_rejecting_draws(self):
        result = _summarize_total_effective_draws(
            [{"effective_draws": 399.9, "n_rejection": 0, "n_gibbs": 1000}],
            1000,
        )

        self.assertEqual(result["effective_draws"], 399.9)
        self.assertEqual(result["raw_draws"], 1000)
        self.assertFalse(result["requirement_met"])


if __name__ == "__main__":
    unittest.main()
